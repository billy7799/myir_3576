# MYC-LR3576 전동카트 카메라 뷰어

Ubuntu 22.04와 Linux 6.1.75 기반 MYC-LR3576에서 전방 스테레오, 바닥 UVC, 후방 광각 카메라를 2×2 화면으로 표시합니다. DEEPX DX-M1M의 YOLO26n으로 전방 사람·사물과 후방 관심 대상을 검출합니다.

| 조작 | 동작 |
|---|---|
| `D` 또는 Front Depth 버튼 | 전방 Depth 표시 전환. OFF에서는 RGB가 상단 중앙에 표시되며 거리 계산은 계속됩니다. |
| `R` 또는 Rear AI 버튼 | 후방 AI 전환. OFF에서는 후방 영상만 표시됩니다. |
| `Q` 또는 `Esc` | 종료 |

## 실행

보드에서 Python 3, OpenCV GUI, NumPy, v4l-utils와 DX-M1M을 구동할 수 있는 DX-RT 환경을 준비합니다. 검증 환경은 DX-RT 3.5.1과 드라이버 2.7.1입니다. 모델은 [DEEPX DX-AllSuite](https://github.com/DEEPX-AI/dx-all-suite)의 YOLO26n COCO DXNN을 사용하며, 대체 경로는 `--dx-model`로 지정할 수 있습니다.

신규 설치 시 보드의 데스크톱 터미널에서 실행합니다.

```bash
mkdir -p ~/nfs
git clone https://github.com/billy7799/myir_3576.git ~/nfs/lr3576_cart_viewer
cd ~/nfs/lr3576_cart_viewer
./run_lr3576_cart_viewer.sh --list
./run_lr3576_cart_viewer.sh
```

바탕화면 아이콘을 만들려면 같은 폴더에서 `./install_lr3576_cart_viewer_launcher.sh`를 실행합니다. 연결 장치, 보정값, 화면 옵션은 [한국어 실행 안내](README_KO.md)를 참고하세요.

전방 거리값은 해당 카메라 보정에 따른 추정치입니다. 바닥 표시는 단차 후보를 뜻합니다.
