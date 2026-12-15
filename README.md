# MYC-LR3576 전동카트 카메라 뷰어

Ubuntu 22.04와 Linux 6.1.75 기반 MYC-LR3576에서 전방 스테레오, 바닥 UVC, 후방 광각 카메라를 2×2 화면으로 표시합니다. DEEPX DX-M1M의 YOLO26n으로 전방 사람·사물과 후방 관심 대상을 검출합니다.

| 조작 | 동작 |
|---|---|
| `D` 또는 Front Depth 버튼 | 전방 Depth 표시 전환. OFF에서는 RGB가 상단 중앙에 표시되며 거리 계산은 계속됩니다. |
| `R` 또는 Rear AI 버튼 | 후방 AI 전환. OFF에서는 후방 영상만 표시됩니다. |
| `Q` 또는 `Esc` | 종료 |

## 설치 및 실행

MYIR LR3576의 Ubuntu 22.04 ARM64에서 DX-M1M을 연결한 뒤 일반 데스크톱 사용자로 실행합니다. GitHub와 Ubuntu 패키지 저장소에 접속할 수 있어야 합니다.

```bash
git clone https://github.com/billy7799/myir_3576.git ~/myir_3576
cd ~/myir_3576
./install_lr3576_cart_viewer.sh
~/nfs/lr3576_cart_viewer/run_lr3576_cart_viewer.sh
```

설치기는 DEEPX 드라이버 2.7.1, DX-RT 3.5.1, Python 바인딩, YOLO26n COCO DXNN을 준비하고 바탕화면에 실행 아이콘을 만듭니다. 기존 드라이버와 런타임이 있으면 재사용합니다. 모델은 공식 DEEPX 저장소에서 내려받아 SHA-256을 확인합니다. 설치 중 뷰어의 추론 코드로 DX-M1M에서 합성 영상 3장을 처리해 모델 출력 형식을 확인합니다.

헤더 없이 설치되는 커널은 MYIR의 `6.1.75 #1 SMP Fri Jun 27 22:50:59 CST 2025` 빌드 중 동봉 드라이버와 설정이 일치하는 경우입니다. 다른 커널에서는 이미 설치된 DX 드라이버나 해당 커널용 MYIR 헤더를 사용합니다. 헤더 패키지가 따로 있으면 `./install_lr3576_cart_viewer.sh --headers-deb /경로/헤더.deb`로 설치합니다. 펌웨어는 설치기가 변경하지 않으며 검증된 버전은 2.7.6입니다.

SSH로 설치하면서 바탕화면 아이콘 생성을 생략하려면 `--no-desktop`을 추가합니다. 카메라를 연결한 뒤 `~/nfs/lr3576_cart_viewer/run_lr3576_cart_viewer.sh --probe 15`로 카메라와 NPU를 함께 점검할 수 있습니다. 연결 장치, 보정값, 화면 옵션은 [한국어 실행 안내](README_KO.md)를 참고하세요.

전방 거리값은 해당 카메라 보정에 따른 추정치입니다. 바닥 표시는 단차 후보를 뜻합니다.
