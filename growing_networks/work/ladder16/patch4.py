s = open('pick.py').read()
s = s.replace('''def best_sep(pf_file="sweep_sep.jsonl", tasks=None):
''', '''def best_sep(pf_file="sweep_sep.jsonl", tasks=None):
    cf = os.path.join(H, "sep_chosen.json" if pf_file == "sweep_sep.jsonl" else pf_file.replace("sweep_sep_", "sep_chosen_").replace(".jsonl", ".json"))
    if os.path.exists(cf):
        return {t: (v[0], v[1]) for t, v in json.load(open(cf)).items()}
''')
open('pick.py', 'w').write(s)
rows = [l for l in open('final_rows.jsonl')]
open('final_rows_unvalidated_sep.jsonl', 'w').writelines(l for l in rows if json.loads(l)["arm"] == "sep_tuned") if False else None
