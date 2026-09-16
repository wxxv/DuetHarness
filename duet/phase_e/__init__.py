"""Phase-E: the harness response.

The pieces here turn a batch of frozen-policy rollouts into an editor training
signal:

    batches.py    pair an evidence batch $B_i$ with a disjoint transfer batch $B_i^+$
    packet.py     compress rollouts into the evidence packet $s_i$ the editor reads
    prompt.py     the editor's task description and action-space schema
    editor.py     sample patches from an editor model
    reward.py     install a patch, rerun both batches, and score $r(P)$
    calibrate.py  how much of a measured $\\Delta_B$ is sampling noise
    probe.py      run the whole chain once with a teacher, and report

`reward.py` is the same function Phase-E's GRPO will call; nothing here trains
anything yet.
"""
