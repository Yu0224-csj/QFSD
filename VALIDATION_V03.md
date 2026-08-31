# QFSD v0.3 validation record

Validation performed in the build environment before packaging:

```text
python -m compileall -q qfsd scripts tests
pytest -q
9 passed
python scripts/smoke_test.py --fast
QFSD smoke test passed
```

The tests cover:

- MMSA-style data loading;
- forward tensor shapes;
- nuisance-gradient role restrictions;
- reconstruction gradients;
- HSIC behavior;
- finite values for all losses;
- ordinal/binary/multimodal auxiliary heads;
- relative-softmax trust normalization;
- MBSA attention-logit bias producing a measurable output change.

Synthetic metrics are connectivity checks only and are not paper results.
Real MOSI performance must be generated on the server using the validation-only
screen, three-seed confirmation, and five-seed final protocol.
