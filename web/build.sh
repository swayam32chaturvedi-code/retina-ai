#!/bin/bash
set -e
mkdir -p assets
curl -fL "https://muse.ai/files/1591508514036445/1166552756273937/dj7vpins336oslmmpj7bwd3v/retina_ai.onnx" -o assets/retina_ai.onnx
curl -fL "https://muse.ai/files/1591508514036445/1731220428623762/w859r0a2igmt5vlnrjvmneek/ort-wasm-simd-threaded.wasm" -o assets/ort-wasm-simd-threaded.wasm
curl -fL "https://muse.ai/files/1591508514036445/1830571434874302/pqb2nhh4y3g7f2f54nupu1kn/ort-wasm-simd-threaded.js" -o assets/ort-wasm-simd-threaded.js
curl -fL "https://muse.ai/files/1591508514036445/1006044765607655/8tmtzqyx25chew24fbzob15b/ort.wasm.min.js" -o assets/ort.wasm.min.js
curl -fL "https://muse.ai/files/1591508514036445/1795971308615263/27eub1pdqyxup4t0bsh8dzho/sample_fundus.png" -o assets/sample_fundus.png
curl -fL "https://muse.ai/files/1591508514036445/1165010732981901/waycylx8zi9n8gdr33egbv6p/gradcam_side_by_side.png" -o assets/gradcam_side_by_side.png
ls -lh assets
