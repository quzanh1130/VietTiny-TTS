"""Vietnamese sentences with English words in them, for every voice.

python data/vi/build_english.py 420      # -> datasets/vi_en/<voice>/text.jsonl, datasets/vi_en/unseen.json
"""
import collections, json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voices import VOICES  # noqa: E402

TERMS = {
    "tech": """Artificial Intelligence|Machine Learning|Deep Learning|Speech Recognition|Natural Language Processing|Text to Speech|Computer Vision|
Big Data|Cloud Computing|Data Science|Neural Network|Open Source|Internet of Things|Blockchain|Virtual Reality|Chatbot|Robot|Software|Hardware|Database|Server|
Backend|Frontend|Framework|Python|JavaScript|Docker|Linux|Windows|Android|Bluetooth|Wifi|Firewall|Malware|Startup|Algorithm|Dashboard|Browser|Website|
Search Engine|Operating System|Programming|Developer|Debug|Testing|Update|Version|Interface|Prompt|Token|Benchmark|Streaming|Transformer|Encoder|Decoder|
Embedding|Pipeline|Fine tuning|Reinforcement Learning|Generative Model|Image Processing|Face Recognition|Voice Assistant|Smart Home|Cyber Security|
AI|API|GPU|CPU|USB|TTS|SQL|HTML|IT|PDF|QR code|Machine Translation|Large Language Model|Edge Computing|Quantum Computing|Data Center|Source Code""",
    "app": """Facebook|YouTube|Google|TikTok|Instagram|Zalo|Gmail|Netflix|Spotify|Microsoft Word|Excel|PowerPoint|Photoshop|Zoom|Telegram|Messenger|Google Maps|
Google Drive|ChatGPT|Shopee|Grab|Twitter|LinkedIn|Amazon|Apple Music|Chrome|Teams|Slack|GitHub|Hugging Face|Canva|Discord|WhatsApp|Outlook|Safari|Notion""",
    "act": """download|upload|login|log out|check|click|copy|paste|share|comment|like|follow|post|chat|search|scan|print|save|restart|reset|install|setup|backup|
block|report|edit|format|submit|confirm|cancel|order|book|call|record|test|review|update|livestream|tag|sync|refresh|zoom in|screenshot""",
    "thing": """email|file|link|video|password|username|account|online|laptop|smartphone|tablet|camera|micro|loa Bluetooth|tai nghe wireless|keyboard|monitor|
hotline|website|album|playlist|podcast|clip|folder|desktop|icon|menu|banner|template|slide|form|voucher|code|sticker|poster|headphone|charger|powerbank|
smartwatch|gift card|e-book|newsletter|notification|profile|avatar|story|trailer|soundtrack""",
    "work": """marketing|sales|manager|leader|team|deadline|meeting|project|feedback|training|workshop|seminar|KPI|budget|content|brand|branding|design|designer|
customer service|freelancer|intern|interview|CV|job description|business|partner|agency|event|campaign|target|report|schedule|teamwork|presentation|
product manager|human resources|remote|full time|part time|office|contract|bonus|director|consultant|supply chain|logistics|e-commerce|digital marketing|
call center|key account|business analyst|project manager|case study|brainstorming|networking|mentor|coaching|leadership|strategy|research""",
    "life": """shopping|sale off|fashion|style|makeup|skincare|serum|gym|yoga|fitness|cardio|coffee|milk tea|fast food|pizza|hamburger|sandwich|cheese|chocolate|
cocktail|buffet|combo|size|check in|check out|resort|homestay|tour|visa|passport|taxi|ticket|vlog|vlogger|blogger|idol|fan|showbiz|gameshow|karaoke|
festival|party|birthday|weekend|happy|crush|single|stress|relax|healthy|vintage|trend|hot trend|rap|rock|jazz|piano|guitar|acoustic|cover|remix|football|
tennis|golf|basketball|marathon|game|gamer|level|team building|road trip|street food|ice cream|night market|sunscreen|sneaker|T-shirt|jacket""",
}
# Never put into the training text: these show whether the model can read words it has not met.
UNSEEN = """computer|natural|intelligence report|speaker|wallet|weather|breakfast|airport|elevator|umbrella|engineer|marathon runner|microphone|calendar|
language center|physics|chemistry|orange juice|traffic|station|keynote|summer camp|thunder|vegetable|weekend sale|bridge|judge|vision board|garage|treasure"""
T = {
    "tech": """{0} đang thay đổi cách con người làm việc.|Anh có hiểu {0} là gì không?|Khóa học này dạy {0} từ cơ bản đến nâng cao.|Công ty tôi vừa ứng dụng {0} vào sản xuất.|
Sự khác nhau giữa {0} và {1} là gì?|Nhóm nghiên cứu kết hợp {0} với {1} để giảm sai sót.|Nhiều sinh viên chọn học {0} vì cơ hội việc làm rất rộng.|
Hôm nay chúng ta sẽ tìm hiểu về {0}, {1} và {2}.|Thật bất ngờ, {0} lại phát triển nhanh đến thế!|Muốn làm về {0} thì phải biết thêm {1}.|
Các thuật ngữ như {0}, {1}, {2} xuất hiện khắp nơi.|Tôi đang thử nghiệm hệ thống {0}, hay còn gọi là {1}.|Lỗi này liên quan đến {0}, không phải do {1}.|
{0} là gì mà ai cũng nhắc tới vậy?|Theo chuyên gia, {0} sẽ còn phổ biến hơn trong vài năm tới.""",
    "app": """Em gửi qua {0} cho chị nhé.|Bạn có dùng {0} không?|Mình thấy bài đó trên {0} tối qua.|Mở {0} lên rồi tìm tên của tôi là ra.|{0} hôm nay bị lỗi, không vào được.|
Tôi thích dùng {0} hơn {1}.|Trời ơi, {0} lại đổi giao diện nữa rồi!|Cả nhà mình đều có tài khoản {0} và {1}.|Chị ấy bán hàng trên {0}, thu nhập khá tốt.|
Thông tin mới nhất được đăng trên {0}, {1} và {2}.""",
    "act": """Bạn {0} giúp mình cái này được không?|Anh nhớ {0} trước khi tắt máy nhé.|Chỉ cần {0} một lần là xong.|Tôi {0} mãi mà không được!|Sau khi {0}, bạn chờ khoảng năm phút.|
Em quên {0} mất rồi, xin lỗi chị.|Muốn {0} thì bấm vào đây.|Đừng {0} khi chưa đọc kỹ hướng dẫn.|Bạn phải {0} rồi mới {1} được.|Ai {0} cái này vậy?""",
    "thing": """Cái {0} này giá bao nhiêu vậy?|Anh gửi {0} cho em chưa?|Tôi để quên {0} ở nhà rồi.|{0} mới đẹp quá trời luôn!|Bạn kiểm tra lại {0} giúp tôi nhé.|
Chị cần {0} hay {1} ạ?|Trong túi có {0}, {1} và một quyển sổ.|{0} của bạn đã hết hạn, vui lòng đổi cái mới.|Sao cái {0} này lạ thế nhỉ?|Đính kèm {0} vào đây là được.|
Dạ, em sẽ gửi {0} cho anh trong hôm nay ạ.""",
    "work": """Chiều nay có buổi họp về {0} lúc ba giờ.|Chị ấy làm {0} được năm năm rồi.|Phần {0} ai phụ trách vậy?|Mình cần thêm người làm {0}.|{0} tháng này tốt hơn tháng trước nhiều!|
Phòng {0} và phòng {1} ngồi cùng một tầng.|Em mới ra trường, muốn thử sức với {0}.|Theo kế hoạch, {0} sẽ bắt đầu vào thứ hai.|Anh có kinh nghiệm về {0} chưa?|
Công việc gồm {0}, {1} và {2}.|Sếp nói {0} lần này rất quan trọng.""",
    "life": """Cuối tuần đi {0} với mình không?|Dạo này ai cũng mê {0}.|Con gái tôi rất thích {0}.|Chưa bao giờ tôi thấy {0} nào hay như vậy!|Ở gần đây có chỗ nào {0} không?|
Tối qua cả nhóm nói chuyện về {0} đến khuya.|{0} hay {1}, bạn thích cái nào hơn?|Bài viết giới thiệu về {0}, {1} và {2}.|Nói đến {0} là nó cười tít mắt.|
Mẹ tôi không hiểu {0} là gì cả.""",
}
split = lambda s: [x.strip() for x in s.replace("\n", "").split("|") if x.strip()]


def main():
    from sea_g2p import G2P, Normalizer

    norm, g2p, rng = Normalizer(), G2P(), random.Random(0)
    vocab = json.load(open("datasets/vi/vocab.json", encoding="utf-8"))
    need, unseen = int(sys.argv[1]) * len(VOICES), split(UNSEEN)
    single = {w.lower() for u in unseen for w in u.split()}
    terms = {k: sorted(set(split(v))) for k, v in TERMS.items()}
    tpl = {k: split(v) for k, v in T.items()}
    pairs = [(k, t) for k in tpl for t in tpl[k]]
    used, seen, rows, uses = collections.Counter(), set(), [], collections.Counter()
    while len(rows) < need:
        k, t = min(rng.sample(pairs, 8), key=lambda x: uses[x[1]] + rng.random())
        n = len(set(re.findall(r"\{\d\}", t)))
        picks = sorted(rng.sample(terms[k], min(len(terms[k]), 30)), key=lambda x: used[x] + rng.random())[:n]
        s = t.format(*picks)
        s = s[0].upper() + s[1:]
        ph = g2p.convert(norm.normalize(s))
        if s in seen or any(c not in vocab for c in ph):
            continue
        seen.add(s), used.update(picks), uses.update([t])
        rows.append({"id": f"en{len(rows):05d}", "text": s, "phonemes": ph, "terms": picks})
    rng.shuffle(rows)
    for k, slug, *_ in VOICES:
        os.makedirs(f"datasets/vi_en/{slug}", exist_ok=True)
        with open(f"datasets/vi_en/{slug}/text.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[k :: len(VOICES)])
    train_words = {w.lower() for r in rows for x in r["terms"] for w in x.split()}
    json.dump([u for u in unseen if not set(u.lower().split()) <= train_words], open("datasets/vi_en/unseen.json", "w"), ensure_ascii=False)
    c = collections.Counter(ch for r in rows for ch in set(r["phonemes"]))
    print(len(rows), "sentences,", len(used), "terms, uses min/max", min(used.values()), max(used.values()), "| rare sounds",
          {x: c[x] for x in "ɚɾæʒʃθðɡɑdʌʊ"}, "| unseen terms that leak", single & train_words)


if __name__ == "__main__":
    main()
