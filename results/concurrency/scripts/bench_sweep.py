#!/usr/bin/env python3
"""bench_sweep.py - concurrency sweep for Mistral 5 NemoChonk Nano on one DGX Spark.

bench_sweep.py [--base http://localhost:8000] --levels 1,2,4,8,16 [--temp 0] [--effort low|high|max|omit] [--max-tokens 600]
               [--tag t0] [--docs DIR] [--out DIR]

Prompts + graders: eval/bench_categories_mistral.py in this repo (8 categories, first 3 prompts of each = its 24-prompt
suite) plus 3 SQL prompts (schema + query, executed in sqlite3 and compared to a reference result) and 3 math word
problems (ANSWER: line, numeric compare) = 30 real prompts. No counting / filler prompts.
The summary prompts read documents from --docs (default: bench-docs/ next to this script): NOTES.md, REPORT.md,
x_article_paste.txt, README.md, tweet.md. They are not shipped; supply your own technical documents under those names.
Without them each summary prompt says "(document missing)" and becomes a short prompt.

Level C: C closed-loop workers. Worker i walks the whole 30-prompt list (interleaved by category) starting at offset
i*30//C, so C copies of the list are in flight at once and every moment mixes categories. Every request carries a
unique cache_salt, so no prompt is served from the prefix cache (cold prefill, honest TTFT).
Per request: TTFT (first streamed token, reasoning or answer), time to first answer token, per-stream throughput
((completion_tokens-1)/(t_end-t_first), same definition as eval/bench_categories_mistral.py), auto score.
Per level: aggregate tok/s over the whole level and over the steady window (all C workers busy), TTFT median/p90,
per-category medians, MTP acceptance from /metrics counter deltas, /metrics sampled every 1 s (running/waiting/KV).
"""
import sys, json, time, re, argparse, urllib.request, subprocess, tempfile, os, statistics, threading, uuid, sqlite3, math
import concurrent.futures
from html.parser import HTMLParser
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://localhost:8000"); ap.add_argument("--model", default="nemochonk-nano")
ap.add_argument("--levels", default="1,2,4,8,16"); ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--effort", default="low", help="reasoning_effort: low|high|max, or omit (server default)")
ap.add_argument("--max-tokens", type=int, default=600); ap.add_argument("--per-cat", type=int, default=3)
ap.add_argument("--tag", default="t0")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw"),
                help="where sweep_<tag>_c<C>.json goes (default: raw/ next to scripts/; holds full model outputs)")
ap.add_argument("--copies", type=int, default=0, help="prompt-list copies per level (default = C)")
ap.add_argument("--docs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench-docs"),
                help="folder with the documents the summary prompts read (default: bench-docs/ next to this script)")
a = ap.parse_args(); URL = a.base.rstrip("/") + "/v1/chat/completions"; MAXTOK = a.max_tokens
def doc(name, cap=5500):
    p = os.path.join(a.docs, name)
    return open(p, encoding="utf-8").read()[:cap] if os.path.exists(p) else "(document missing)"

# ---- prompts below copied verbatim from eval/bench_categories_mistral.py in this repo
# ------------------------------------------------------------------ prompts
P = []  # (id, category, prompt, grader-spec)
# coding: (tests appended to the model's code; exec'd)
P += [("code1", "coding", "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns the merged list sorted by start. Return only one ```python code block.",
       {"tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\nassert merge_intervals([[5,6],[1,2]])==[[1,2],[5,6]]"}),
      ("code2", "coding", "Write a Python function parse_duration(s) that converts strings like '1h30m15s', '45s', '2h', '3m', '1h1s' into total seconds (int). Units may be omitted but always appear in h, m, s order. Return only one ```python code block.",
       {"tests": "assert parse_duration('1h30m15s')==5415\nassert parse_duration('45s')==45\nassert parse_duration('2h')==7200\nassert parse_duration('3m')==180\nassert parse_duration('1h1s')==3601"}),
      ("code3", "coding", "Write a Python function top_k_frequent(words, k) returning the k most frequent words, most frequent first; ties broken alphabetically. Return only one ```python code block.",
       {"tests": "assert top_k_frequent(['b','a','c','a','b','a'],2)==['a','b']\nassert top_k_frequent(['x','y'],1)==['x']\nassert top_k_frequent(['z','z','y','y','x'],2)==['y','z']\nassert top_k_frequent([],3)==[]"}),
      ("code4", "coding", "This binary search has a bug that can make it loop forever. Return the corrected function only, as one ```python code block, same name and signature.\n\ndef binary_search(a, target):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] == target:\n            return mid\n        if a[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return -1",
       {"tests": "assert binary_search([1,3,5,7,9],7)==3\nassert binary_search([1,3,5,7,9],2)==-1\nassert binary_search([],1)==-1\nassert binary_search([1],1)==0\nassert binary_search([1,2],2)==1\nassert binary_search([1,3,5,7,9],9)==4"}),
      ("code5", "coding", "Write a Python function roman_to_int(s) converting a Roman numeral string to an integer. Return only one ```python code block.",
       {"tests": "assert roman_to_int('XIV')==14\nassert roman_to_int('MCMXCIV')==1994\nassert roman_to_int('IX')==9\nassert roman_to_int('LVIII')==58\nassert roman_to_int('III')==3"})]
SUF = "\n\nGive your final answer on the last line exactly as: ANSWER: <answer>"
P += [("reason1", "reasoning", "Ana is twice as old as Ben. In 6 years Ana will be 1.5 times Ben's age. How old is Ben now?" + SUF, {"answer": "6"}),
      ("reason2", "reasoning", "A fair coin is flipped 4 times. What is the probability of exactly 2 heads? Give a fraction in lowest terms." + SUF, {"answer": "3/8", "alt": ["0.375"]}),
      ("reason3", "reasoning", "Five runners finish a race. Dee finishes before Eve but after Cal. Bo finishes last. Al finishes before Cal. Who finishes third?" + SUF, {"answer": "Dee"}),
      ("reason4", "reasoning", "Two trains 300 km apart travel toward each other at 70 km/h and 80 km/h. A bird flying at 120 km/h goes back and forth between them until they meet. How many km does the bird fly?" + SUF, {"answer": "240"}),
      ("reason5", "reasoning", "What is the remainder when 7^100 is divided by 5?" + SUF, {"answer": "1"})]
JS = "\n\nOutput only the JSON, no prose, no code fences."
P += [("json1", "json", "Extract into a JSON object with keys invoice_id (integer), customer (string), issued (ISO date string), amount (number), due_days (integer):\n\n\"Invoice 4471 was issued to Marta Ruiz on 2026-03-14 for $1,250.50, due in 30 days.\"" + JS,
       {"json": {"invoice_id": 4471, "customer": "Marta Ruiz", "issued": "2026-03-14", "amount": 1250.5, "due_days": 30}}),
      ("json2", "json", "Convert this CSV to a JSON array of objects with numeric qty and price:\n\nname,qty,price\napple,3,0.5\npear,2,0.75" + JS,
       {"json": [{"name": "apple", "qty": 3, "price": 0.5}, {"name": "pear", "qty": 2, "price": 0.75}]}),
      ("json3", "json", "Fix this invalid JSON and output only the corrected JSON:\n\n{'user': 'sam', 'tags': ['a', 'b',], 'active': True}" + JS,
       {"json": {"user": "sam", "tags": ["a", "b"], "active": True}}),
      ("json4", "json", "Return a JSON object mapping each city to the arithmetic mean of its temperatures:\n\n{\"Oslo\": [2, 4, 6], \"Cairo\": [30, 32], \"Lima\": [18, 19, 20, 21]}" + JS,
       {"json": {"Oslo": 4, "Cairo": 31, "Lima": 19.5}}),
      ("json5", "json", "Produce a JSON object with exactly these keys and values: id = integer 7, name = string \"Widget\", price = number 19.99, in_stock = boolean true, tags = array of strings [\"tools\", \"home\"]." + JS,
       {"json": {"id": 7, "name": "Widget", "price": 19.99, "in_stock": True, "tags": ["tools", "home"]}})]
HS = "\n\nOutput only the HTML."
P += [("html1", "html", "Write a complete HTML5 page: a <header> containing an <h1> that reads Spark Bench and a <nav> with three links (Home, Results, Method), then a <main> containing a <section id=\"summary\"> with one paragraph." + HS,
       {"html": {"doctype": True, "tags": {"header": 1, "h1": 1, "nav": 1, "main": 1, "section": 1, "p": 1}, "min_tags": {"a": 3}, "ids": ["summary"], "text": ["Spark Bench", "Home", "Results", "Method"]}}),
      ("html2", "html", "Write an HTML <table> with a <thead> row of Lane, Decode tok/s, TTFT s and a <tbody> with two rows: NVFP4, 64.0, 1.54 and EXL3, 61.5, 0.52." + HS,
       {"html": {"tags": {"table": 1, "thead": 1, "tbody": 1}, "min_tags": {"th": 3, "td": 6}, "text": ["NVFP4", "64.0", "1.54", "EXL3", "61.5", "0.52"]}}),
      ("html3", "html", "Write an HTML <form> with: a required email input with id=\"email\", a <select id=\"lane\"> with the options NVFP4 and EXL3, a <textarea id=\"notes\">, and a submit <button>." + HS,
       {"html": {"tags": {"form": 1, "select": 1, "textarea": 1, "button": 1}, "min_tags": {"option": 2}, "ids": ["email", "lane", "notes"], "attrs": [("input", "type", "email"), ("input", "required", None)]}}),
      ("html4", "html", "Write an accessible site navigation: a skip link <a href=\"#main\" class=\"skip\">Skip to content</a>, then <nav aria-label=\"Main\"> containing a <ul> of four <li> items each with an <a>." + HS,
       {"html": {"tags": {"nav": 1, "ul": 1}, "min_tags": {"li": 4, "a": 5}, "attrs": [("nav", "aria-label", "Main"), ("a", "class", "skip"), ("a", "href", "#main")]}}),
      ("html5", "html", "Write an HTML card component with an inline <style> block: a <div class=\"card\"> containing an <img> with an alt attribute, an <h2>, a <p>, and an <a class=\"btn\">." + HS,
       {"html": {"tags": {"style": 1, "img": 1, "h2": 1, "p": 1}, "min_tags": {"div": 1, "a": 1}, "attrs": [("div", "class", "card"), ("a", "class", "btn"), ("img", "alt", None)]}})]
P += [("prose1", "prose", "Explain what tensor parallelism is to a smart high-school student, in 120 to 180 words.", {"words": (120, 180)}),
      ("prose2", "prose", "Write a product description of 80 to 120 words for a compact AI workstation with 128 GB of unified memory. Do not use the words revolutionary, game-changing, or unleash.", {"words": (80, 120), "banned": ["revolutionary", "game-changing", "unleash"]}),
      ("prose3", "prose", "Write a professional email under 150 words politely declining a meeting request and proposing two specific alternative times next week.", {"words": (30, 150)}),
      ("prose4", "prose", "In 150 to 200 words, argue for or against benchmarking language models with synthetic prompts. Take one side clearly.", {"words": (150, 200)}),
      ("prose5", "prose", "In 100 to 150 words, explain in plain language why time to first token matters more than tokens per second for a chat assistant. Use exactly one concrete analogy.", {"words": (100, 150)})]
P += [("story1", "narrative", "Write a 150 to 250 word short story in first person that includes the words lantern, ledger and thunder, contains at least two lines of dialogue, and ends with a twist.", {"words": (150, 250), "must": ["lantern", "ledger", "thunder"], "quotes": 2}),
      ("story2", "narrative", "Write a 120 to 200 word fable with a talking fox. State the moral in the final sentence, starting with the word Moral:", {"words": (120, 200), "must": ["fox", "Moral:"]}),
      ("story3", "narrative", "Write a 200 to 300 word scene: two engineers arguing at 2 a.m. about a benchmark result. Mostly dialogue; no narration longer than one sentence at a time.", {"words": (200, 300), "quotes": 6}),
      ("story4", "narrative", "Write a 100 to 150 word micro-story told entirely in second person, present tense, set in a data center during a power outage.", {"words": (100, 150), "must": ["you"]}),
      ("story5", "narrative", "Write a 150 to 250 word story for children aged 6 to 8 about a robot learning to wait. Exactly three paragraphs.", {"words": (150, 250), "paragraphs": 3})]
P += [("sum1", "summary", "Summarize the following notes in exactly 3 bullet points, each one sentence.\n\n---\n" + doc("NOTES.md"), {"bullets": 3}),
      ("sum2", "summary", "Summarize the following report in one paragraph of at most 80 words.\n\n---\n" + doc("REPORT.md"), {"words": (20, 80), "paragraphs": 1}),
      ("sum3", "summary", "In exactly two sentences, summarize what the following text says about quality.\n\n---\n" + doc("x_article_paste.txt", 7000), {"sentences": 2}),
      ("sum4", "summary", "Summarize the following README in 3 bullets labeled What, How, Credits.\n\n---\n" + doc("README.md"), {"bullets": 3, "must": ["What", "How", "Credits"]}),
      ("sum5", "summary", "Turn the following into a single tweet of at most 280 characters. Output only the tweet.\n\n---\n" + doc("tweet.md", 3000), {"chars": 280})]
P += [("fmt1", "format", "List exactly 7 prime numbers greater than 50, one per line, ascending. Output nothing else.", {"primes": 7}),
      ("fmt2", "format", "Output a markdown table with the columns Lane | Context | KV pool and two rows: NVFP4 with 262,144 and 295,230; EXL3 with 1,048,576 and 1,396,551. Output nothing else.", {"table_rows": 2, "text": ["262,144", "295,230", "1,048,576", "1,396,551"]}),
      ("fmt3", "format", "Reply with the sentence 'The quick brown fox jumps over the lazy dog' with the words in reverse order, all lowercase, no punctuation. Output only the result.", {"exact": "dog lazy the over jumps fox brown quick the"}),
      ("fmt4", "format", "In at most 20 words: why should a unified-memory machine drop its page cache before loading a large model?", {"words": (1, 20)}),
      ("fmt5", "format", "Write a haiku about a GPU fan: three lines, 5-7-5 syllables. Output only the three lines.", {"lines": 3})]

# ------------------------------------------------------------------ added for this sweep: SQL (3) + math word problems (3)
SQL_SETUP = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), order_date TEXT NOT NULL, amount REAL NOT NULL);
CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT NOT NULL, dept TEXT NOT NULL, salary INTEGER NOT NULL);
CREATE TABLE sales (id INTEGER PRIMARY KEY, sale_date TEXT NOT NULL, amount REAL NOT NULL);
INSERT INTO customers VALUES (1,'Ana','Austin'),(2,'Ben','Boston'),(3,'Cy','Austin'),(4,'Di','Denver'),(5,'Ed','Boston'),(6,'Flo','Chicago');
INSERT INTO orders VALUES (1,1,'2026-01-03',120.00),(2,1,'2026-01-19',310.50),(3,3,'2026-02-02',95.25),(4,2,'2026-02-11',400.00),
 (5,5,'2026-02-14',180.00),(6,4,'2026-03-01',75.00),(7,4,'2026-03-09',220.00),(8,2,'2026-03-15',60.00),(9,3,'2026-03-22',30.00),(10,4,'2026-03-30',150.00);
INSERT INTO employees VALUES (1,'Ava','Eng',150),(2,'Ben','Eng',150),(3,'Cal','Eng',140),(4,'Dan','Sales',90),(5,'Eve','Sales',95),
 (6,'Fay','Sales',95),(7,'Gus','Ops',80),(8,'Hal','Ops',85),(9,'Ida','Ops',80),(10,'Jo','Ops',70);
INSERT INTO sales VALUES (1,'2025-12-20',500.00),(2,'2026-01-05',120.50),(3,'2026-01-28',80.25),(4,'2026-02-10',300.00),
 (5,'2026-03-03',90.00),(6,'2026-03-17',110.00),(7,'2026-04-02',260.75);
"""
SQL_SCHEMA = """CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), order_date TEXT NOT NULL, -- 'YYYY-MM-DD'
                     amount REAL NOT NULL);
CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT NOT NULL, dept TEXT NOT NULL, salary INTEGER NOT NULL);
CREATE TABLE sales (id INTEGER PRIMARY KEY, sale_date TEXT NOT NULL, -- 'YYYY-MM-DD'
                    amount REAL NOT NULL);"""
SQ = "SQLite schema:\n\n" + SQL_SCHEMA + "\n\n"
SQE = " Return only one ```sql code block containing a single SELECT statement."
P += [("sql1", "sql", SQ + "Write one query that returns, for each city, the number of orders and the total order amount, keeping only cities whose total is greater than 500. Columns in this order: city, order_count, total_amount. Sort by total_amount descending." + SQE,
       {"ref": "SELECT c.city, COUNT(*), SUM(o.amount) AS t FROM orders o JOIN customers c ON c.id=o.customer_id GROUP BY c.city HAVING SUM(o.amount)>500 ORDER BY t DESC"}),
      ("sql2", "sql", SQ + "Write one query that returns the two highest-paid employees in each department, using a window function. When salaries tie, the alphabetically earlier name ranks higher, and never return more than two rows per department. Columns in this order: dept, name, salary. Sort by dept ascending, then salary descending, then name ascending." + SQE,
       {"ref": "SELECT dept, name, salary FROM (SELECT dept, name, salary, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC, name ASC) rn FROM employees) WHERE rn<=2 ORDER BY dept, salary DESC, name"}),
      ("sql3", "sql", SQ + "Write one query that returns one row per calendar month of 2026 that has sales (month formatted 'YYYY-MM'): the month, the total sales amount for that month, and the change in total versus the previous month in 2026 (NULL for the first month of 2026). Columns in this order: month, total, change. Sort by month ascending." + SQE,
       {"ref": "SELECT m, t, t - LAG(t) OVER (ORDER BY m) FROM (SELECT strftime('%Y-%m', sale_date) m, SUM(amount) t FROM sales WHERE sale_date >= '2026-01-01' AND sale_date < '2027-01-01' GROUP BY m) ORDER BY m"})]
P += [("math1", "math", "Maya buys 7 notebooks at $3.40 each and pays with a $50 bill. With her change she then buys 3 pens at $1.25 each. How many dollars does she have left?" + SUF, {"num": 22.45}),
      ("math2", "math", "Pipe A fills a tank in 6 hours and pipe B fills it in 4 hours. A drain empties a full tank in 12 hours. The tank starts empty and all three are opened at the same time. After how many hours is the tank full?" + SUF, {"num": 3}),
      ("math3", "math", "A cyclist rides 12 km at 12 km/h and then 60 km at 20 km/h. What is her average speed for the whole trip, in km/h?" + SUF, {"num": 18})]

# ---- graders below copied verbatim from eval/bench_categories_mistral.py in this repo
# ------------------------------------------------------------------ graders
def words(t): return len(re.findall(r"\b[\w'’-]+\b", t))
def strip_fences(t):
    m = re.search(r"```(?:json|html|python)?\s*(.*?)```", t, re.S); return m.group(1) if m else t
def first_json(t):
    t = strip_fences(t).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        i = t.find(opener); j = t.rfind(closer)
        if i != -1 and j > i:
            try: return json.loads(t[i:j + 1])
            except Exception: pass
    return None
def jeq(x, y):
    if isinstance(x, bool) or isinstance(y, bool): return x is y
    if isinstance(x, (int, float)) and isinstance(y, (int, float)): return abs(x - y) < 1e-6
    if isinstance(x, dict) and isinstance(y, dict): return x.keys() == y.keys() and all(jeq(x[k], y[k]) for k in x)
    if isinstance(x, list) and isinstance(y, list): return len(x) == len(y) and all(jeq(p, q) for p, q in zip(x, y))
    return isinstance(x, str) and isinstance(y, str) and x.strip() == y.strip()
class HP(HTMLParser):
    def __init__(s): super().__init__(); s.tags = {}; s.attrs = []; s.stack = []; s.bad = 0; s.text = []
    VOID = {"img", "input", "br", "hr", "meta", "link", "source"}
    def handle_starttag(s, tag, attrs):
        s.tags[tag] = s.tags.get(tag, 0) + 1; s.attrs.append((tag, dict(attrs)))
        if tag not in s.VOID: s.stack.append(tag)
    def handle_endtag(s, tag):
        if tag in s.VOID: return
        if s.stack and s.stack[-1] == tag: s.stack.pop()
        elif tag in s.stack:
            while s.stack and s.stack[-1] != tag: s.stack.pop(); s.bad += 1
            s.stack.pop()
        else: s.bad += 1
    def handle_data(s, d): s.text.append(d)
def grade_html(spec, out):
    h = HP(); raw = strip_fences(out); h.feed(raw); checks = []
    if spec.get("doctype"): checks.append(("doctype", "<!doctype html>" in raw.lower()))
    for t, n in spec.get("tags", {}).items(): checks.append((f"{t}x{n}", h.tags.get(t, 0) == n))
    for t, n in spec.get("min_tags", {}).items(): checks.append((f"{t}>={n}", h.tags.get(t, 0) >= n))
    ids = {at.get("id") for _, at in h.attrs}
    for i in spec.get("ids", []): checks.append((f"id={i}", i in ids))
    for tag, k, v in spec.get("attrs", []):
        checks.append((f"{tag}[{k}{'=' + v if v else ''}]", any(t == tag and k in at and (v is None or at.get(k) == v) for t, at in h.attrs)))
    txt = " ".join(h.text)
    for s in spec.get("text", []): checks.append((f"text:{s}", s in txt))
    checks.append(("balanced", h.bad == 0 and not h.stack or all(t in ("html", "body", "head") for t in h.stack)))
    return sum(ok for _, ok in checks) / len(checks), [c for c, ok in checks if not ok]
def grade_code(spec, out):
    code = strip_fences(out)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + "\n".join(f"try:\n    {t}\n    print('PASS')\nexcept Exception as e:\n    print('FAIL', type(e).__name__)" for t in spec["tests"].splitlines())); path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10); lines = r.stdout.splitlines()
        passed = sum(l == "PASS" for l in lines); total = len(spec["tests"].splitlines())
        return passed / total, ([] if passed == total else [f"{passed}/{total} tests" + (" · " + r.stderr.strip().splitlines()[-1][:80] if r.stderr.strip() else "")])
    except subprocess.TimeoutExpired: return 0.0, ["timeout (infinite loop?)"]
    finally: os.unlink(path)
def is_prime(n): return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))
def grade(cat, spec, out):
    """-> (score 0..1 or None when only a judge can rank it, list of failed checks)"""
    fails = []
    if cat == "coding": return grade_code(spec, out)
    if cat == "reasoning":
        m = re.findall(r"ANSWER:\s*(.+)", out); got = (m[-1] if m else out.strip().splitlines()[-1] if out.strip() else "").strip().strip("*` .")
        got = re.sub(r"\s*(km|kilometers?|degrees?|°|years?( old)?|dollars?|\$)\s*$", "", got, flags=re.I).strip().strip("*` .")  # units are not the answer
        ok = got.replace(" ", "").lower() == spec["answer"].lower() or got in spec.get("alt", [])
        try: ok = ok or abs(float(got) - float(spec["answer"])) < 1e-6
        except ValueError: pass
        return (1.0 if ok else 0.0), ([] if ok else [f"got {got[:30]!r}"])
    if cat == "json":
        got = first_json(out); ok = got is not None and jeq(got, spec["json"]); return (1.0 if ok else 0.0), ([] if ok else ["json mismatch" if got is not None else "no parsable json"])
    if cat == "html": return grade_html(spec["html"], out)
    # constraint checks (prose / narrative / summary / format)
    checks = []
    if "words" in spec: lo, hi = spec["words"]; w = words(out); checks.append((f"words {w} in {lo}-{hi}", lo <= w <= hi))
    if "chars" in spec: checks.append((f"chars {len(out.strip())}<={spec['chars']}", len(out.strip()) <= spec["chars"]))
    for m_ in spec.get("must", []): checks.append((f"has {m_}", m_.lower() in out.lower()))
    for b in spec.get("banned", []): checks.append((f"no {b}", b.lower() not in out.lower()))
    if "quotes" in spec: checks.append((f"dialogue>={spec['quotes']}", len(re.findall(r"[\"“][^\"”]{2,}[\"”]", out)) >= spec["quotes"]))
    if "paragraphs" in spec: checks.append((f"paragraphs={spec['paragraphs']}", len([p for p in re.split(r"\n\s*\n", out.strip()) if p.strip()]) == spec["paragraphs"]))
    if "bullets" in spec: checks.append((f"bullets={spec['bullets']}", len(re.findall(r"^\s*(?:[-*•]|\d+[.)])\s+", out, re.M)) == spec["bullets"]))
    if "sentences" in spec: checks.append((f"sentences={spec['sentences']}", len(re.findall(r"[^.!?]+[.!?]", out.strip())) == spec["sentences"]))
    if "lines" in spec: checks.append((f"lines={spec['lines']}", len([l for l in out.strip().splitlines() if l.strip()]) == spec["lines"]))
    if "exact" in spec: checks.append(("exact", re.sub(r"\s+", " ", out.strip().strip("\"'`.").lower()) == spec["exact"]))
    if "primes" in spec:
        nums = [int(x) for x in re.findall(r"\b\d+\b", out)]
        checks.append((f"7 primes>50 ascending", len(nums) == spec["primes"] and all(is_prime(n) and n > 50 for n in nums) and nums == sorted(nums)))
    if "table_rows" in spec:
        rows = [l for l in out.splitlines() if l.strip().startswith("|") and not re.match(r"^\s*\|[\s:-]+\|", l)]
        checks.append((f"table rows={spec['table_rows']}+header", len(rows) == spec["table_rows"] + 1))
    for s in spec.get("text", []): checks.append((f"text:{s}", s in out))
    if not checks: return None, []
    return sum(ok for _, ok in checks) / len(checks), [c for c, ok in checks if not ok]


def _sql_db():
    c = sqlite3.connect(":memory:"); c.executescript(SQL_SETUP); return c
def _rows_eq(x, y):
    if len(x) != len(y): return False
    for r1, r2 in zip(x, y):
        if len(r1) != len(r2): return False
        for p, q in zip(r1, r2):
            if p is None or q is None:
                if p is not q: return False
            elif isinstance(p, (int, float)) and isinstance(q, (int, float)):
                if abs(p - q) > 0.005: return False
            elif str(p) != str(q): return False
    return True
def grade_sql(spec, out):
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", out, re.S | re.I); code = (m.group(1) if m else out).strip()
    stmts = [s.strip() for s in code.split(";") if s.strip() and re.match(r"^\s*(SELECT|WITH)\b", s.strip(), re.I)]
    if not stmts: return 0.0, ["no SELECT found"]
    db = _sql_db()
    try:
        got = db.execute(stmts[-1]).fetchall()
    except Exception as e:
        return 0.0, ["sql error: " + str(e)[:60]]
    exp = db.execute(spec["ref"]).fetchall()
    return (1.0, []) if _rows_eq(got, exp) else (0.0, [f"rows differ: got {str(got)[:60]}"])
def grade_math(spec, out):
    m = re.findall(r"ANSWER:\s*(.+)", out); got = (m[-1] if m else "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", got.replace(",", ""))
    ok = bool(nums) and abs(float(nums[0]) - spec["num"]) < 0.01
    return (1.0 if ok else 0.0), ([] if ok else [f"got {got.strip()[:30]!r}"])
def grade2(cat, spec, out):
    if cat == "sql": return grade_sql(spec, out)
    if cat == "math": return grade_math(spec, out)
    return grade(cat, spec, out)


# ------------------------------------------------------------------ prompt list (first N per category, interleaved by category)
P = [p for p in P if int(re.sub(r"\D", "", p[0]) or 0) <= a.per_cat]
CATS = []
for p in P:
    if p[1] not in CATS: CATS.append(p[1])
by = {c: [p for p in P if p[1] == c] for c in CATS}
ORDER = [by[c][k] for k in range(max(len(v) for v in by.values())) for c in CATS if k < len(by[c])]

# ------------------------------------------------------------------ /metrics
MET = a.base.rstrip("/") + "/metrics"
def scrape():
    txt = urllib.request.urlopen(MET, timeout=10).read().decode()
    d = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.startswith("vllm:"): continue
        m = re.match(r"^(vllm:[a-zA-Z_:]+)(\{[^}]*\})?\s+([-0-9.eE+naNinf]+)$", line)
        if not m: continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if name.endswith("_created"): continue
        pos = re.search(r'position="(\d+)"', labels)
        key = name + (f"[{pos.group(1)}]" if pos else "")
        if 'finished_reason=' in labels: key += "[" + re.search(r'finished_reason="(\w+)"', labels).group(1) + "]"
        if name.endswith("_bucket"): continue
        d[key] = d.get(key, 0.0) + val
    return d
def mtp(d0, d1):
    dr = d1.get("vllm:spec_decode_num_drafts_total", 0) - d0.get("vllm:spec_decode_num_drafts_total", 0)
    dt = d1.get("vllm:spec_decode_num_draft_tokens_total", 0) - d0.get("vllm:spec_decode_num_draft_tokens_total", 0)
    ac = d1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - d0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    pp = [round((d1.get(f"vllm:spec_decode_num_accepted_tokens_per_pos_total[{k}]", 0) - d0.get(f"vllm:spec_decode_num_accepted_tokens_per_pos_total[{k}]", 0)) / dr, 3) if dr else None for k in range(3)]
    return {"drafts": int(dr), "draft_tokens": int(dt), "accepted_tokens": int(ac), "draft_acceptance_rate": round(ac / dt, 3) if dt else None,
            "mean_acceptance_length": round(1 + ac / dr, 3) if dr else None, "per_position_acceptance": pp}
class Sampler(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.stop = False; s.rows = []
    def run(s):
        while not s.stop:
            try:
                d = scrape(); s.rows.append((time.time(), d.get("vllm:num_requests_running", -1), d.get("vllm:num_requests_waiting", -1), d.get("vllm:kv_cache_usage_perc", -1)))
            except Exception: pass
            time.sleep(1.0)

# ------------------------------------------------------------------ streaming call
def call(prompt):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": a.temp, "top_p": 1.0, "min_p": 0.0,
            "max_tokens": MAXTOK, "stream": True, "stream_options": {"include_usage": True}, "cache_salt": uuid.uuid4().hex}
    if a.effort != "omit": body["reasoning_effort"] = a.effort
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_ans = None; txt = []; rc = 0; usage = {}; fin = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            j = json.loads(data)
            if j.get("usage"): usage = j["usage"]
            for ch in j.get("choices", []):
                d = ch.get("delta", {}); c = d.get("content"); r_ = d.get("reasoning") or d.get("reasoning_content")
                if r_:
                    rc += len(r_)
                    if t_first is None: t_first = time.time()
                if c:
                    now = time.time()
                    if t_first is None: t_first = now
                    if t_ans is None: t_ans = now
                    txt.append(c)
                if ch.get("finish_reason"): fin = ch["finish_reason"]
    t_end = time.time(); ct = usage.get("completion_tokens", 0)
    dec = (ct - 1) / (t_end - t_first) if (t_first and t_end > t_first and ct > 1) else None
    return {"t_start": t0, "t_first": t_first, "t_end": t_end, "ttft_s": round((t_first or t_end) - t0, 3), "ttfa_s": round(t_ans - t0, 3) if t_ans else None,
            "wall_s": round(t_end - t0, 3), "completion_tokens": ct, "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "prompt_tokens": usage.get("prompt_tokens", 0), "decode_tok_s": round(dec, 2) if dec else None, "reasoning_chars": rc, "finish": fin, "output": "".join(txt)}

def run_one(item, worker, C):
    pid, cat, prompt, spec = item
    try: r = call(prompt)
    except Exception as exc:
        r = {"t_start": time.time(), "t_first": None, "t_end": time.time(), "ttft_s": None, "ttfa_s": None, "wall_s": None, "completion_tokens": 0, "reasoning_tokens": None,
             "prompt_tokens": 0, "decode_tok_s": None, "reasoning_chars": 0, "finish": "error: %s" % str(exc)[:150], "output": ""}
    try: score, fails = grade2(cat, spec, r["output"])
    except Exception as exc: score, fails = 0.0, ["grader error " + str(exc)[:60]]
    r.update({"id": pid, "category": cat, "worker": worker, "score": score, "fails": fails})
    return r

def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v: return None
    k = (len(v) - 1) * q; f = math.floor(k); c = math.ceil(k)
    return v[f] if f == c else v[f] + (v[c] - v[f]) * (k - f)
def med(v): return pct(v, 0.5)

def run_level(C):
    copies = a.copies or C
    lists = []
    for w in range(C):
        off = (w * len(ORDER)) // C
        lst = ORDER[off:] + ORDER[:off]
        lists.append(lst * max(1, copies // C) if copies >= C else lst[: max(1, len(ORDER) * copies // C)])
    # wait for the server to be idle (other clients may share this endpoint)
    pre = scrape(); waited = 0.0; t_w = time.time()
    while pre.get("vllm:num_requests_running", 0) + pre.get("vllm:num_requests_waiting", 0) > 0 and waited < 180:
        time.sleep(3); waited = time.time() - t_w; pre = scrape()
    pre_running = pre.get("vllm:num_requests_running", 0)
    print(f"== C{C}: {sum(len(l) for l in lists)} requests ({copies} list copies), running before = {pre_running:.0f} (waited {waited:.0f}s), {time.strftime('%H:%M:%S')}", flush=True)
    smp = Sampler(); smp.start()
    t0 = time.time(); results = []; worker_done = {}
    lock = threading.Lock()
    def worker(w):
        for it in lists[w]:
            r = run_one(it, w, C)
            with lock: results.append(r)
            if len(results) % max(1, C * 3) == 0 or C == 1:
                print(f"  [c{C} w{w:02d}] {r['id']:7} {r['category']:9} ttft {r['ttft_s'] if r['ttft_s'] is not None else -1:6.2f}s  {r['decode_tok_s'] or 0:6.1f} tok/s  {r['completion_tokens']:4} tok  {r['finish']}  score={r['score']}", flush=True)
        worker_done[w] = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex: list(ex.map(worker, range(C)))
    t1 = time.time(); smp.stop = True; time.sleep(1.2); post = scrape()
    ok = [r for r in results if r["t_first"]]
    tot = sum(r["completion_tokens"] for r in results)
    w0 = t0; w1 = min(worker_done.values())
    def in_window(r, lo, hi):
        if not r["t_first"] or r["t_end"] <= r["t_first"]: return 0.0
        ov = max(0.0, min(hi, r["t_end"]) - max(lo, r["t_first"]))
        return r["completion_tokens"] * ov / (r["t_end"] - r["t_first"])
    steady_tok = sum(in_window(r, w0, w1) for r in ok)
    gen_delta = post.get("vllm:generation_tokens_total", 0) - pre.get("vllm:generation_tokens_total", 0)
    rows = smp.rows
    run_vals = [x[1] for x in rows if t0 + 2 <= x[0] <= w1]
    summary = {}
    for c in CATS:
        rs = [r for r in results if r["category"] == c]
        sc = [r["score"] for r in rs if r["score"] is not None]
        summary[c] = {"n": len(rs), "decode_med_tok_s": med([r["decode_tok_s"] for r in rs]), "ttft_med_s": med([r["ttft_s"] for r in rs]),
                      "ttfa_med_s": med([r["ttfa_s"] for r in rs]), "tokens_med": med([r["completion_tokens"] for r in rs]),
                      "auto_score": round(sum(sc) / len(sc), 3) if sc else None, "length_capped": sum(r["finish"] == "length" for r in rs)}
    errs = [r for r in results if str(r["finish"]).startswith("error")]
    sc_all = [r["score"] for r in results if r["score"] is not None]
    out = {"concurrency": C, "copies": copies, "n_requests": len(results), "errors": len(errs), "temp": a.temp, "reasoning_effort": a.effort, "max_tokens": MAXTOK,
           "ts_start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "wall_s": round(t1 - t0, 2),
           "total_completion_tokens": tot, "agg_tok_s_wall": round(tot / (t1 - t0), 2),
           "steady_window_s": round(w1 - w0, 2), "agg_tok_s_steady": round(steady_tok / (w1 - w0), 2) if w1 > w0 else None,
           "server_generation_tokens_delta": int(gen_delta), "server_gen_tok_s": round(gen_delta / (t1 - t0), 2),
           "per_stream_decode_med_tok_s": med([r["decode_tok_s"] for r in ok]), "per_stream_decode_p10_tok_s": pct([r["decode_tok_s"] for r in ok], 0.1),
           "per_stream_decode_mean_tok_s": round(statistics.mean([r["decode_tok_s"] for r in ok if r["decode_tok_s"]]), 2),
           "ttft_med_s": med([r["ttft_s"] for r in ok]), "ttft_p90_s": pct([r["ttft_s"] for r in ok], 0.9),
           "ttfa_med_s": med([r["ttfa_s"] for r in ok]), "ttfa_p90_s": pct([r["ttfa_s"] for r in ok], 0.9),
           "prompt_tokens_med": med([r["prompt_tokens"] for r in ok]), "completion_tokens_med": med([r["completion_tokens"] for r in ok]),
           "auto_score": round(sum(sc_all) / len(sc_all), 3) if sc_all else None, "length_capped": sum(r["finish"] == "length" for r in results),
           "mtp": mtp(pre, post), "running_before": pre_running, "waited_for_idle_s": round(waited, 1),
           "running_in_steady_window": {"mean": round(statistics.mean(run_vals), 2) if run_vals else None, "min": min(run_vals) if run_vals else None, "max": max(run_vals) if run_vals else None},
           "max_waiting": max([x[2] for x in rows], default=None), "kv_usage_max": max([x[3] for x in rows], default=None),
           "prefix_cache_hits_delta": post.get("vllm:prefix_cache_hits_total", 0) - pre.get("vllm:prefix_cache_hits_total", 0),
           "summary": summary, "sampler": rows, "items": results}
    path = os.path.join(a.out, f"sweep_{a.tag}_c{C}.json"); json.dump(out, open(path, "w"), indent=1)
    print(f"== C{C} done in {t1 - t0:.0f}s: agg {out['agg_tok_s_wall']} tok/s (steady {out['agg_tok_s_steady']}), per-stream med {out['per_stream_decode_med_tok_s']} tok/s, "
          f"TTFT med {out['ttft_med_s']}s p90 {out['ttft_p90_s']}s, MTP len {out['mtp']['mean_acceptance_length']}, running in window {out['running_in_steady_window']}, "
          f"errors {len(errs)}, score {out['auto_score']} -> {path}", flush=True)
    for c, s in summary.items(): print(f"    {c:10} decode {s['decode_med_tok_s']}  ttft {s['ttft_med_s']}  tokens {s['tokens_med']}  score {s['auto_score']}  capped {s['length_capped']}", flush=True)
    return out

os.makedirs(a.out, exist_ok=True)
miss = [p[0] for p in ORDER if p[1] == "summary" and "(document missing)" in p[2]]
if miss:
    print(f"WARNING: documents for {', '.join(miss)} not found in {a.docs}. Those prompts say '(document missing)' "
          "and are much shorter than in the published run (pass --docs DIR).", flush=True)
print(f"{len(ORDER)} prompts: " + ", ".join(f"{c}={len(by[c])}" for c in CATS) + f" | temp {a.temp} effort {a.effort} max_tokens {MAXTOK}", flush=True)
for C in [int(x) for x in a.levels.split(",")]:
    run_level(C); time.sleep(5)
