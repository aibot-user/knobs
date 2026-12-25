"""Figure 1: included papers per month, from screen-summary.json."""
import json, pathlib; C = pathlib.Path(__file__).parent; d = json.load(open(C / "screen-summary.json")); m = {k: sum(v.values()) for k, v in d["months"].items()}
W, H, L, B, T = 640, 230, 40, 34, 34; mx = max(m.values()); bw = (W - L - 10) / len(m); s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Included papers per month" font-family="system-ui,sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="#fff"/><text x="{L}" y="18" font-weight="600" fill="#222">Included papers by month of first submission, 2026</text>']
for i, (k, v) in enumerate(m.items()):
    h = v / mx * (H - T - B - 14); x = L + i * bw; s.append(f'<rect x="{x + 4:.1f}" y="{H - B - h:.1f}" width="{bw - 8:.1f}" height="{h:.1f}" fill="#2563a8"/><text x="{x + bw / 2:.1f}" y="{H - B - h - 5:.1f}" text-anchor="middle" fill="#444">{v}</text><text x="{x + bw / 2:.1f}" y="{H - B + 17}" text-anchor="middle" fill="#666">{"Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[int(k[5:]) - 1]}</text>')
(C.parent / "paper/fig-months.svg").write_text("".join(s) + "</svg>")
