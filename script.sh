set -e
rm -rf build
mkdir -p build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug .
cd build
ninja
./matmul_driver -1
cd ..
