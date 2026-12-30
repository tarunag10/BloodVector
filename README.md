# BloodVector

Native Blood exact nearest-neighbor search over bounded nonnegative integer vectors. Calculates squared Euclidean distance and uses first input order to break ties. Up to 4096 vectors, 1024 coordinates each, coordinates at most 1,000,000. Duplicate or empty IDs rejected. This is an experimental linear scan, not a floating-point ANN vector database.

Uses the versioned [BloodWorks](https://github.com/tarunag10/BloodWorks) core. Requires Blood 0.0.26 and Clang 16+. See tests/cases.json for input and output.

```sh
blood pkg lock
blood check
blood lint
blood test
blood test --engine native
blood build blood_vector.main -o app
python3 tests/integration.py
blood bench
```
