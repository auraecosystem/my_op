git branch -m master main
git fetch origin
git branch -u origin/main main
git remote set-head origin -a
cmake -S native_ops -B build/native_ops
cmake --build build/native_ops --parallel
ctest --test-dir build/native_ops --output-on-failure
