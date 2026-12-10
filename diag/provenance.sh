#!/bin/bash
# Check 4: are the shipped "Ours" weights complete, consistent with the config, and traceable in git history?
# Only model files and code are compared; no evaluation-result file is opened.
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
OLD=20f96df^   # parent of the "code cleanup for rlwp" commit that added rlwp/models

echo "== file sets, input dims, ensemble distinctness"
$PY - <<'EOF'
import torch, glob, os, yaml, numpy as np
spec={"Lift/test":("Lift",3),"Stack/test":("Stack",6),"NutAssembly/test":("NutAssembly",3),"PickPlace/bread/test":("PickPlace",3),
      "Door/without_latch/test":("Door",6),"Door/with_latch/test":("Door",6)}
for pth,(cfg,nobj) in spec.items():
    sd=yaml.safe_load(open(f"rlwp/cfg/task/{cfg}.yaml"))["env"]["state_dim"]
    files=sorted(os.path.basename(f) for f in glob.glob(f"rlwp/models/{pth}/model_*"))
    exp=sorted(f"model_{w}_{i}" for w in (1,2) for i in range(10))
    ok=all(tuple(torch.load(f"rlwp/models/{pth}/model_{w}_{i}",map_location="cpu")["linear1.weight"].shape)==(128,w*sd+nobj) for w in (1,2) for i in range(10))
    distinct=len({tuple(np.round(torch.load(f"rlwp/models/{pth}/model_2_{i}",map_location="cpu")["linear3.weight"].numpy().ravel(),6)) for i in range(10)})
    print(f"{pth}: {len(files)} files, expected set: {files==exp}, input dims match config: {ok}, distinct wp2 members: {distinct}/10")
EOF

echo "== git history of the shipped Ours weights/logs"
for d in Lift/test Stack/test NutAssembly/test PickPlace/bread/test Door/without_latch/test Door/with_latch/test; do
  echo "$d: added in $(git log --diff-filter=A --format='%h %ad' --date=short -- rlwp/models/$d/model_2_0) ; commits touching it: $(git log --format=%h -- rlwp/models/$d | wc -l | tr -d ' ')"
done
git show --find-renames --name-status --format='%h %ad %s' --date=short 20f96df | awk 'NR==1{print "cleanup commit:",$0} NR>1{c[$1]++} END{for(k in c) printf "  status %s: %d files\n", k, c[k]}'

echo "== do any shipped model blobs exist anywhere in the pre-cleanup tree?"
git ls-tree -r $OLD | grep -E "/model_[12]_[0-9]$" | awk '{print $3}' | sort -u > /tmp/old_blobs_$$.txt
echo "pre-cleanup Ours model files: $(git ls-tree -r $OLD | grep -cE '/model_[12]_[0-9]$')"
for d in Lift/test Stack/test NutAssembly/test PickPlace/bread/test Door/without_latch/test Door/with_latch/test; do
  m=$(git ls-tree HEAD rlwp/models/$d/ | grep /model_ | awk '{print $3}' | grep -c -F -f /tmp/old_blobs_$$.txt)
  echo "$d: $m/20 shipped model blobs found pre-cleanup"
done
b=$(git rev-parse HEAD:Baselines/SAC-vanilla/models/Lift/test/models); echo "positive control (SAC Lift baseline weights present pre-cleanup): $(git ls-tree -r $OLD | grep -c $b)"
rm -f /tmp/old_blobs_$$.txt

echo "== pre-cleanup candidates evaluated in diag (model files only)"
for a in "Door/with_latch_test" ; do
  same=1; for w in 1 2; do for i in 0 1 2 3 4 5 6 7 8 9; do [ "$(git rev-parse $OLD:ours/models/$a/model_${w}_$i)" = "$(git rev-parse $OLD:ours/models/Door/Door_with_latch/test/model_${w}_$i)" ] || same=0; done; done
  echo "ours/models/$a identical to ours/models/Door/Door_with_latch/test (all 20 files): $([ $same = 1 ] && echo yes || echo no)"
done

echo "== eval / statistics code before the cleanup"
echo "rlwp/eval.py first added in: $(git log --diff-filter=A --format='%h %ad' --date=short -- rlwp/eval.py)"
echo "deleted in cleanup: $(git show --name-status --format= 20f96df | grep -E '^D.*(eval).*\.py$' | tr '\n' ' ')"
echo "pre-cleanup top-level eval_rewards.py (PickPlace pooling): folders line -> $(git show $OLD:eval_rewards.py | grep -E '^folders')"
