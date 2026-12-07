"""adim_olcum.py — aynı süreçte K=0 ve K=2 training_step süresi (CPU, bert-tiny, batch 32 × len 128; ÖLÇÜM DEĞİL, uygulama
ek yükü denetimi: K=2 oranı ≈ 2 olmalı, belirgin fazlası gereksiz iş demektir). Çıktı kayitlar/adim_olcum.json"""
import json, os, statistics, sys, tempfile, time
from pathlib import Path
WS = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(WS / "data" / "hf_cache")); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, transformers  # noqa: E401
from freelb_trainer import FreeLBTrainer
M, R = "prajjwal1/bert-tiny", "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
torch.manual_seed(0); torch.set_num_threads(4)
tok = transformers.AutoTokenizer.from_pretrained(M, revision=R)
enc = tok(["markets rallied on strong earnings and oil prices"] * 32, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
girdi = {**enc, "labels": torch.zeros(32, dtype=torch.long)}
sonuc = {}
with tempfile.TemporaryDirectory() as td:
    for k in (0, 2, 0, 2):
        os.environ["FREELB_K"] = str(k)
        model = transformers.AutoModelForSequenceClassification.from_pretrained(M, revision=R, num_labels=4)
        t = FreeLBTrainer(model=model, args=transformers.TrainingArguments(output_dir=td, use_cpu=True, report_to="none"))
        t.current_gradient_accumulation_steps = 1
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        sure = []
        for i in range(25):
            ts = time.perf_counter(); t.training_step(model, {a: b.clone() for a, b in girdi.items()}); opt.step(); opt.zero_grad()
            sure.append(time.perf_counter() - ts)
        sonuc.setdefault(f"k{k}", []).append(statistics.median(sure[5:]))
o = {"k0_medyan_sn": min(sonuc["k0"]), "k2_medyan_sn": min(sonuc["k2"]), "tekrarlar": sonuc}
o["oran_k2_k0"] = o["k2_medyan_sn"] / o["k0_medyan_sn"]
print(json.dumps(o, indent=1)); (Path(__file__).parent / "kayitlar" / "adim_olcum.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
