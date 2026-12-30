import json, pathlib, subprocess
root = pathlib.Path(__file__).resolve().parents[1]
for case in json.loads((root / "tests/cases.json").read_text()):
    result = subprocess.run([str(root / "app")], input=json.dumps(case["input"]), text=True, capture_output=True, timeout=10, check=True)
    assert json.loads(result.stdout) == case["expected"], result
for malformed in ("{", "null", "garbage"):
    result = subprocess.run([str(root / "app")], input=malformed, text=True, capture_output=True, timeout=10)
    assert result.returncode == 2, result
print("Integration fixtures passed")
