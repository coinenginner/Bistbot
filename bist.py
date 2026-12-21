"""
BIST Yukselis Tarayici: Borsa Istanbul hisselerinde hacim/kirilim/trend skoru, alarm ve backtest.
  python bist.py backtest      (once bunu calistir)
  python bist.py scan
Veri: Yahoo Finance (.IS), 15 dk gecikmeli olabilir. Evren: asagidaki liste (tickers.txt varsa onu kullanir).
Kar garantisi vermez, yatirim tavsiyesi degildir.
"""
import argparse, json, os
from datetime import datetime
import numpy as np, pandas as pd, requests

NTFY_TOPIC = os.environ.get("NTFY_TOPIC") or ""
BENCH = "XU100.IS"
MIN_TL_VOL = 5_000_000   # 20 gunluk ort. gunluk TL hacmi (likidite filtresi)
COST = 0.004             # gidis-donus komisyon+kayma varsayimi (%0.4)
ROCKET, H = 0.15, 5      # "yukselis": 5 gunde %15+ zirve
ALERT = 70               # alarm skoru (backtest sonucuna gore ayarla)
TICKERS = """AKBNK ARCLK ASELS BIMAS EKGYO ENKAI EREGL FROTO GARAN GUBRF HALKB ISCTR KCHOL KOZAL KRDMD MGROS ODAS OYAKC
PETKM PGSUS SAHOL SASA SISE SOKM TAVHL TCELL THYAO TKFEN TOASO TSKB TTKOM TUPRS ULKER VAKBN VESTL YKBNK DOHOL AEFES AKSEN
ALARK ALFAS BRSAN BTCIM CANTE CCOLA CIMSA DOAS EGEEN ENJSA GESAN GLYHO HEKTS IPEKE ISGYO ISMEN KONTR KORDS KOZAA LOGO MAVI
MIATK OTKAR PRKME QUAGR REEDR SKBNK SMRTG SNGYO TABGD TMSN TURSG ZOREN ASTOR AGHOL AKFYE ANSGR BERA BIOEN BRYAT BUCIM CWENE
EUPWR FENER GENIL GSDHO GWIND HDFGS INDES IZMDC JANTS KARSN KAREL KLSER KMPUR KZBGY MPARK NTHOL NUHCM ORGE PENTA PSGYO RALYH
RGYAS SDTTR SELEC SUNTK TATGD TRGYO TRILC TUKAS ULUUN VAKKO VBTYZ YEOTK YYLGD ADEL AKSA ALBRK ALKIM ALGYO AYDEM BAGFS BASGZ
BFREN BIGCH BJKAS BOSSA BRMEN CEMTS CLEBI DEVA DGNMO DMSAS ECILC ECZYT EGGUB EMKEL ENERY ESEN FONET FORTE GARFA GEDZA GOLTS
GOZDE GRSEL HATSN HLGYO HUNER ICBCT INFO INVEO IEYHO ISDMR ISFIN KATMR KCAER KLKIM KNFRT LIDER LMKDC MAGEN MEDTR NATEN NETAS
ONCSM PAPIL PETUN PINSU PKENT POLHO PRDGS RNPOL RYSAS SAFKR SANEL SANKO SARKY SEKFK SKTAS SMART TARKM TETMT TEZOL TKNSA
TLMAN TRCAS TTRAK TUCLK ULAS VERUS VESBE YGGYO YUNSA ZEDUR""".split()


def tickers():
    if os.path.exists("tickers.txt"):
        return [x.strip().upper() + ".IS" for x in open("tickers.txt") if x.strip()]
    return [t + ".IS" for t in TICKERS]


def download(tk, period):
    import yfinance as yf
    out = {}
    for i in range(0, len(tk), 100):
        ch = tk[i:i + 100]
        raw = yf.download(ch, period=period, group_by="ticker", auto_adjust=False, threads=True, progress=False)
        if not isinstance(raw.columns, pd.MultiIndex):
            raw = pd.concat({ch[0]: raw}, axis=1)
        for t in ch:
            try:
                df = raw[t].dropna(subset=["Close"])
                if len(df):
                    out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                pass
    return out


def feats(df, bench=None):
    c, h, l, o, v = (df[k].astype(float) for k in ("Close", "High", "Low", "Open", "Volume"))
    d = pd.DataFrame(index=df.index)
    d["close"], d["open"], d["high"], d["low"] = c, o, h, l
    d["rvol"] = v / v.rolling(20).mean().shift(1).replace(0, np.nan)
    d["tl_vol"] = (c * v).rolling(20).mean()
    d["ret1"], d["ret5"] = c / c.shift(1) - 1, c / c.shift(5) - 1
    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    bw = (4 * c.rolling(20).std() / sma20).rolling(60).rank(pct=True)
    d["brk"] = c > h.rolling(20).max().shift(1)
    d["sq"] = bw.rolling(10).min() <= 0.2
    d["trend"] = (c > sma20) & (c > sma50)
    delta = c.diff()
    up, dn = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    obv = (np.sign(delta).fillna(0) * v).cumsum()
    d["obv_up"] = (obv > obv.shift(20)) & (obv > obv.rolling(20).mean())
    rs = (c / c.shift(20) - 1) - (bench.pct_change(20).reindex(df.index).ffill() if bench is not None else 0)
    d["rs_up"] = rs > 0
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["tavan"] = d.ret1 >= 0.095  # tavan: ertesi gun alinamaz, sinyal sayilmaz
    r = d["rsi"]
    d["score"] = (np.select([(d.rvol >= 3).to_numpy(), (d.rvol >= 2).to_numpy(), (d.rvol >= 1.5).to_numpy()], [25, 15, 8], 0)
                  + d.brk * 20 + d.sq * 15 + d.trend * 15 + ((r >= 50) & (r <= 70)) * 10 + d.obv_up * 8 + d.rs_up * 7)
    d["elig"] = d.tl_vol >= MIN_TL_VOL
    d["ok"] = d.elig & ~d.tavan & (d.ret5 <= 0.15)
    return d


def write_json(name, obj):
    os.makedirs("docs", exist_ok=True)
    clean = lambda x: None if isinstance(x, float) and x != x else ({k: clean(v) for k, v in x.items()} if isinstance(x, dict)
                      else [clean(v) for v in x] if isinstance(x, list) else x)
    json.dump(clean(obj), open(os.path.join("docs", name), "w", encoding="utf-8"), ensure_ascii=False)


def page_url():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    return f"https://{repo.split('/')[0].lower()}.github.io/{repo.split('/')[1]}/" if "/" in repo else None


def notify(title, msg):
    if not NTFY_TOPIC:
        print("[ntfy ayarlanmamis]", title, "\n", msg)
        return
    hd = {"Title": title, "Priority": "high"}
    if page_url():
        hd["Click"] = page_url()
    requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode("utf-8"), headers=hd, timeout=15)


def scan():
    data = download(tickers() + [BENCH], "9mo")
    bm = data.pop(BENCH, None)
    bench = bm["Close"] if bm is not None else None
    items = []
    for t, df in data.items():
        if len(df) < 70:
            continue
        f = feats(df, bench)
        r = f.iloc[-1]
        if not r.elig:
            continue
        sig = [s for s, ok in ((f"Hacim x{r.rvol:.1f}", r.rvol >= 1.5), ("20 gun zirvesi kirildi", r.brk), ("Sikismadan cikis", r.sq),
                               ("Trend ustu", r.trend), ("OBV artiyor", r.obv_up), ("Endeksten guclu", r.rs_up)) if ok]
        fl = (["TAVAN: ertesi gun alinamayabilir"] if r.tavan else []) + (["5 gunde %15+ yukselmis: gec kalinmis olabilir"] if r.ret5 > 0.15 else [])
        items.append(dict(ticker=t.replace(".IS", ""), price=round(float(r.close), 2), score=int(r.score), rvol=round(float(r.rvol), 1),
                          ret5=round(float(r.ret5) * 100, 1), rsi=round(float(r.rsi), 0), signals=sig, flags=fl, alert=bool(r.score >= ALERT and r.ok),
                          stop=round(float(r.close - 2 * r.atr), 2), target=round(float(r.close + 4 * r.atr), 2),
                          spark=[round(float(x), 2) for x in df["Close"].tail(30)]))
    items.sort(key=lambda x: -x["score"])
    al = [i for i in items if i["alert"]][:10]
    write_json("data.json", dict(generated_at=datetime.utcnow().isoformat() + "Z", universe=len(items), alerts=len(al), items=items[:25]))
    if al:
        notify("BIST Alarm", "\n\n".join(f"{i['ticker']}  {i['price']} TL  skor {i['score']}\n  {', '.join(i['signals'])}\n  Stop {i['stop']} | Hedef {i['target']}" for i in al)
               + "\n\nYatirim tavsiyesi degildir.")
    print(f"{len(items)} hisse tarandi, {len(al)} alarm")


def backtest():
    data = download(tickers() + [BENCH], "2y")
    bm = data.pop(BENCH, None)
    bench = bm["Close"] if bm is not None else None
    fr = []
    for t, df in data.items():
        if len(df) < 150:
            continue
        f = feats(df, bench)
        e = f.open.shift(-1)
        for k in (1, 3, 5, 10):
            f[f"r{k}"] = f.close.shift(-k) / e - 1 - COST
        f["mfe"] = f.high[::-1].rolling(H).max()[::-1].shift(-1) / e - 1
        for thr in (50, 60, 70, 80):
            m, last, keep = (f.score >= thr) & f.ok, -5, np.zeros(len(f), bool)
            for i, x in enumerate(m.to_numpy()):
                if x and i - last >= 5:
                    keep[i], last = True, i
            f[f"s{thr}"] = keep
        fr.append(f)
    a = pd.concat(fr)
    a = a[a.elig & ~a.tavan & a.r5.notna() & a.mfe.notna()]
    mid = a.index.sort_values()[len(a) // 2]

    def st(s, n):
        if len(s) < 20:
            return dict(name=n, n=int(len(s)))
        return dict(name=n, n=int(len(s)), win5=round(float((s.r5 > 0).mean() * 100), 1), r1=round(float(s.r1.mean() * 100), 2),
                    r3=round(float(s.r3.mean() * 100), 2), r5=round(float(s.r5.mean() * 100), 2), r10=round(float(s.r10.mean() * 100), 2),
                    hit=round(float((s.mfe >= ROCKET).mean() * 100), 1))
    rows = [st(a, "Taban: tum uygun gunler")] + [st(a[a[f"s{t}"]], f"Skor {t}+") for t in (50, 60, 70, 80)]
    half = {n: [st(a[a[f"s{n}"] & (a.index <= mid)], "ilk").get("r5"), st(a[a[f"s{n}"] & (a.index > mid)], "ikinci").get("r5")] for n in (60, 70)}
    write_json("backtest.json", dict(generated_at=datetime.utcnow().isoformat() + "Z", days=int(len(a)), cost=COST, rocket=ROCKET, rows=rows, halves=half))
    print(f"{len(a):,} gun-hisse | maliyet %{COST*100:.1f}")
    for r in rows:
        print(r)
    print("yari donem r5:", half, "| Not: evren bugunku liste (survivorship bias), sonuclar iyimser olabilir")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "backtest"])
    scan() if ap.parse_args().mode == "scan" else backtest()
