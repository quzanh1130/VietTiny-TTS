//! VietTiny-TTS: text in, 24 kHz mono `f32` audio out, piece by piece.
use anyhow::{anyhow, Context as _, Result};
use ort::{
    environment::Environment,
    session::{builder::GraphOptimizationLevel, Session, SessionInputValue},
    value::{DynValue, Tensor, TensorElementType, ValueType},
};
use rquickjs::{Array, ArrayBuffer, CatchResultExt, Context, Ctx, Function, IntoJs, Module, Promise, Runtime, Value};
use std::{borrow::Cow, cell::RefCell, collections::HashMap, fs, io::Read, path::{Path, PathBuf}};

pub const SAMPLE_RATE: u32 = 24000;
const FIXED: [&str; 5] = ["phoneme_chunk", "voice_vec", "commit_len", "hint", "log_dur"];

fn open_model(env: &Environment, path: &Path, threads: usize) -> Result<Session> {
    let make = || -> ort::Result<Session> {
        let mut b = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
        if threads > 0 {
            b = b.with_intra_threads(threads)?;
        }
        b.commit_from_file(path)
    };
    make().map_err(|e| anyhow!("{}: {e}", path.display()))
}

pub struct Passage {
    pub english: bool,
    pub ids: Vec<i64>,
}

/// Text -> phoneme ids, by running web/g2p.js in QuickJS.
struct TextReader {
    ctx: Context,
    _rt: Runtime,
}

impl TextReader {
    fn new(env: &Environment, web: &Path, bridge: &Path, vocab: &str) -> Result<Self> {
        let mut lexicon = String::new();
        flate2::read::GzDecoder::new(fs::File::open(web.join("lexicon.txt.gz"))?).read_to_string(&mut lexicon)?;
        let code = fs::read_to_string(web.join("g2p.js"))? + "\n" + &fs::read_to_string(bridge)?;
        let letters = web.join("letters.onnx");
        let letters = if letters.exists() { Some(RefCell::new(open_model(env, &letters, 1)?)) } else { None };

        let rt = Runtime::new()?;
        rt.set_max_stack_size(0);
        let ctx = Context::full(&rt)?;
        ctx.with(|ctx| -> Result<()> {
            if let Some(model) = letters {
                let f = Function::new(ctx.clone(), move |ids: Vec<i64>| run_letters(&mut model.borrow_mut(), ids));
                ctx.globals().set("runLetters", f)?;
            }
            Module::evaluate(ctx.clone(), "g2p", code).and_then(|p| p.finish::<()>()).catch(&ctx).map_err(|e| anyhow!("{e}"))?;
            let open: Function = ctx.globals().get("open")?;
            open.call::<_, ()>((lexicon, vocab)).catch(&ctx).map_err(|e| anyhow!("{e}"))
        })?;
        Ok(Self { ctx, _rt: rt })
    }

    fn read(&self, text: &str) -> Result<Vec<Passage>> {
        let lines: String = self.ctx.with(|ctx| -> Result<String> {
            let read: Function = ctx.globals().get("read")?;
            read.call::<_, Promise>((text,)).and_then(|p| p.finish::<()>()).catch(&ctx).map_err(|e| anyhow!("{e}"))?;
            Ok(ctx.globals().get("result")?)
        })?;
        lines
            .lines()
            .map(|l| {
                let n = l.split(' ').map(str::parse).collect::<Result<Vec<i64>, _>>()?;
                Ok(Passage { english: n[0] != 0, ids: n[1..].to_vec() })
            })
            .collect()
    }
}

/// What letters.onnx says: scores of `classes` sounds at each of `steps` steps.
struct Sounds {
    data: Vec<f32>,
    steps: i64,
    classes: i64,
}

impl<'js> IntoJs<'js> for Sounds {
    fn into_js(self, ctx: &Ctx<'js>) -> rquickjs::Result<Value<'js>> {
        let out = Array::new(ctx.clone())?;
        out.set(0, ArrayBuffer::new(ctx.clone(), self.data)?)?;
        out.set(1, self.steps)?;
        out.set(2, self.classes)?;
        out.into_js(ctx)
    }
}

/// letters.onnx sounds out words that are in no list.
fn run_letters(model: &mut Session, ids: Vec<i64>) -> rquickjs::Result<Sounds> {
    let mut run = || -> ort::Result<Sounds> {
        let y = model.run(ort::inputs!["letters" => Tensor::from_array(([1, ids.len()], ids.clone()))?])?;
        let (shape, data) = y["sounds"].try_extract_tensor::<f32>()?;
        Ok(Sounds { data: data.to_vec(), steps: shape[1], classes: shape[2] })
    };
    run().map_err(|e| rquickjs::Error::new_from_js_message("letters", "sounds", e.to_string()))
}

struct State {
    name: String,
    shape: Vec<i64>,
    int: bool,
}

pub struct VietTiny {
    dir: PathBuf,
    main: Session,
    rhythm: Session,
    reader: TextReader,
    states: Vec<State>,
    voices: HashMap<(String, bool), Vec<f32>>,
}

impl VietTiny {
    /// `repo`: the VietTiny-TTS folder. `threads`: 0 = as many as there are cores.
    pub fn new(repo: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let repo = repo.as_ref();
        let dir = repo.join("models/viettiny");
        let env = ort::init().with_name("viettiny").build()?;
        let main = open_model(&env, &dir.join("viettiny_int8.onnx"), threads)?;
        // Every input beyond the five of the text is a state: it starts at zero and comes back as "new_<name>".
        let states = main
            .inputs()
            .iter()
            .filter(|i| !FIXED.contains(&i.name()))
            .map(|i| match i.dtype() {
                ValueType::Tensor { ty, shape, .. } => Ok(State { name: i.name().into(), shape: shape.iter().map(|&d| d.max(1)).collect(), int: *ty == TensorElementType::Int64 }),
                _ => Err(anyhow!("unexpected input {}", i.name())),
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            rhythm: open_model(&env, &dir.join("viettiny_rhythm.onnx"), 1)?,
            reader: TextReader::new(&env, &repo.join("web"), &repo.join("examples/native/bridge.js"), &fs::read_to_string(dir.join("vocab.json"))?)?,
            voices: HashMap::new(),
            dir,
            main,
            states,
        })
    }

    pub fn read(&self, text: &str) -> Result<Vec<Passage>> {
        self.reader.read(text)
    }

    /// Give the audio to `sink` as soon as each piece is ready.
    pub fn stream(&mut self, text: &str, voice: &str, mut sink: impl FnMut(&[f32])) -> Result<()> {
        for (i, p) in self.read(text)?.iter().enumerate() {
            if i > 0 {
                sink(&vec![0.0; SAMPLE_RATE as usize / 5]);
            }
            let v = self.voice(voice, p.english)?;
            self.passage(&p.ids, v, &mut sink)?;
        }
        Ok(())
    }

    pub fn synthesize(&mut self, text: &str, voice: &str) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.stream(text, voice, |x| out.extend_from_slice(x))?;
        Ok(out)
    }

    fn voice(&mut self, name: &str, english: bool) -> Result<Vec<f32>> {
        let key = (name.to_string(), english);
        if let Some(v) = self.voices.get(&key) {
            return Ok(v.clone());
        }
        let floats = |p: PathBuf| -> Result<Vec<f32>> {
            let b = fs::read(&p).with_context(|| format!("no voice {}", p.display()))?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let mut v = floats(self.dir.join(format!("voices/{name}.bin")))?;
        if english {
            // the same timbre with another rhythm: the first part is replaced
            let e = floats(self.dir.join(format!("voices/en/{name}.bin")))?;
            v[..e.len()].copy_from_slice(&e);
        }
        self.voices.insert(key, v.clone());
        Ok(v)
    }

    fn passage(&mut self, ids: &[i64], voice: Vec<f32>, sink: &mut impl FnMut(&[f32])) -> Result<()> {
        let n = ids.len();
        let voice = Tensor::from_array(([1, voice.len()], voice))?;
        // The rhythm network reads the whole passage once
        let text = self.rhythm.run(ort::inputs!["phonemes" => Tensor::from_array(([1, n], ids.to_vec()))?, "voice_vec" => &voice])?;
        let (shape, hint) = text["hint"].try_extract_tensor::<f32>()?;
        let (_, dur) = text["log_dur"].try_extract_tensor::<f32>()?;
        let width = shape[2] as usize;

        let mut state: Vec<DynValue> = self
            .states
            .iter()
            .map(|s| {
                let k = s.shape.iter().product::<i64>() as usize;
                Ok(if s.int { Tensor::from_array((s.shape.clone(), vec![0i64; k]))?.into_dyn() } else { Tensor::from_array((s.shape.clone(), vec![0f32; k]))?.into_dyn() })
            })
            .collect::<ort::Result<_>>()?;

        // Pieces of 2, 10, 18... phonemes: the first sound comes early, the rest goes fast
        let (mut pos, mut chunk) = (0, 2);
        while pos < n {
            let commit = chunk.min(n - pos);
            let end = n.min(pos + commit + 160);
            let w = end - pos;
            let mut x: Vec<(Cow<str>, SessionInputValue)> = vec![
                ("phoneme_chunk".into(), Tensor::from_array(([1, w], ids[pos..end].to_vec()))?.into()),
                ("voice_vec".into(), (&voice).into()),
                ("commit_len".into(), Tensor::from_array(([1], vec![commit as i64]))?.into()),
                ("hint".into(), Tensor::from_array(([1, w, width], hint[pos * width..end * width].to_vec()))?.into()),
                ("log_dur".into(), Tensor::from_array(([1, w], dur[pos..end].to_vec()))?.into()),
            ];
            for (s, v) in self.states.iter().zip(state.drain(..)) {
                x.push((s.name.as_str().into(), v.into()));
            }
            let mut y = self.main.run(x)?;
            sink(y["audio_chunk"].try_extract_tensor::<f32>()?.1);
            for s in &self.states {
                state.push(y.remove(format!("new_{}", s.name)).ok_or_else(|| anyhow!("no new_{}", s.name))?);
            }
            pos += commit;
            chunk += 8;
        }
        Ok(())
    }
}
