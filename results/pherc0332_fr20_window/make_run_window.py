"""Build run_window.sh from the team's own run_main.sh: same relocation of the frozen scorer, same fit and held-back pass,
but the z window, the arm and the evaluation set are arguments. usage: make_run_window.py run_main.sh > run_window.sh"""
import sys
s=open(sys.argv[1]).read(); head=s[:s.index('case $MODE in')]
import re
head=re.sub(r"\( cd \"\$MAINF\" && sha256sum[^\n]*\n","",head)
head=head.replace("--author) AUTHOR=$2; shift 2;;","--author) AUTHOR=$2; shift 2;; --arm) ARM=$2; shift 2;; --store) WI=$2; shift 2;; --steps) STEPS=$2; shift 2;;")
head=head.replace("--train-records","--eval-set $DATA/eval/window_eval_set.json --train-records",1)
body=s[s.index('  [ -n "$LAS" ]'):s.index('  echo "$(date) run_main $P start')]
body=body.replace('json.dump(d, open(sys.argv[2],','if len(sys.argv) > 5 and sys.argv[5]: d["winding_inference"] = sys.argv[5]\njson.dump(d, open(sys.argv[2],').replace('"$DATA/umbilicus/umbilicus.json" "$MAN" <<','"$DATA/umbilicus/umbilicus.json" "$MAN" "${WI:-}" <<')
body=body.replace('"$MAINF/inputs/overrides_$T.json"','"$OUT/overrides/overrides_$T.json"')
tail='''  T=W_${ARM}_s${SEED}_${STEPS:-10000}
  "$PY" - "$MAINF/inputs/overrides_Va_FR20_s${SEED}_10k.json" "$OUT/overrides/overrides_$T.json" "$ARM" "${STEPS:-10000}" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); c["z_begin"], c["z_end"] = 1600, 4700; c["optimizer_num_training_steps"] = int(sys.argv[4]); c["object_store_refresh_links"] = False
if sys.argv[3] == "W": c.update(input_use_winding_inference=True, dense_spacing_mode="winding_model", loss_weight_dense_spacing=12.0)
json.dump(c, open(sys.argv[2], "w"), indent=1)
PYEOF
  fit "$T" "$OUT/overrides/overrides_$T.json"; held "$T"; echo "$(date) WINDOW_DONE $T"
'''
print(head+body+tail)
