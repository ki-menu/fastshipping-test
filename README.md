# model_test

가장 기본적인 4-stage PyTorch UNet 테스트 폴더입니다.

## 파일 구성
- `unet.py`: 기본 UNet (`DoubleConv`, `Down`, `Up`, `UNet`, raw logits 출력)
- `test_unet.py`: 파라미터 수 확인, forward shape 테스트(`256x256`, `255x255`), dummy 1-step backward 테스트

## 실행 방법
```powershell
cd model_test
python test_unet.py
```

기본 Python에 `torch`가 없으면 `conda activate vlm-od` 등 PyTorch가 설치된 환경에서 실행하세요.
