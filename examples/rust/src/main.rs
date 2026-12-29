//! cargo run --release -- "Xin chào các bạn!" out.wav [voice] [threads]
//! cargo run --release -- --bench [threads]
use anyhow::Result;
use std::time::Instant;
use viettiny::{VietTiny, SAMPLE_RATE};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(text) = args.first() else {
        println!("viettiny \"text\" out.wav [voice] [threads]\nviettiny --bench [threads]");
        return Ok(());
    };
    let bench = text == "--bench";
    let threads = args.get(if bench { 1 } else { 3 }).map_or(Ok(0), |x| x.parse())?;
    let t = Instant::now();
    let mut tts = VietTiny::new(REPO, threads)?;
    let load = ms(t);

    if !bench {
        let t = Instant::now();
        let audio = tts.synthesize(text, args.get(2).map_or("hai_dang", |s| s))?;
        let took = ms(t);
        let spec = hound::WavSpec { channels: 1, sample_rate: SAMPLE_RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(args.get(1).map_or("out.wav", |s| s), spec)?;
        for x in &audio {
            w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        w.finalize()?;
        println!("{:.2} s of audio in {took:.0} ms (models loaded in {load:.0} ms)", audio.len() as f64 / SAMPLE_RATE as f64);
        return Ok(());
    }
    for line in std::fs::read_to_string(format!("{REPO}/examples/native/bench.txt"))?.lines() {
        let (mut text, mut first, mut total, mut samples) = (vec![], vec![], vec![], 0);
        for i in 0..23 {
            let t = Instant::now();
            tts.read(line)?;
            let a = ms(t);
            let mut b = 0.0;
            samples = 0;
            let t = Instant::now();
            tts.stream(line, "hai_dang", |x| {
                if samples == 0 {
                    b = ms(t);
                }
                samples += x.len();
            })?;
            let c = ms(t);
            if i > 2 {
                text.push(a);
                first.push(b);
                total.push(c);
            }
        }
        println!("{{\"load\": {load:.1}, \"text\": {:.2}, \"first\": {:.2}, \"total\": {:.2}, \"audio\": {:.3}}}", median(text), median(first), median(total), samples as f64 / 24000.0);
    }
    Ok(())
}
