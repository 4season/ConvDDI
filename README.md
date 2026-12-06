# 💊 ConvDDI

**Conv**olutional Neural Network for **D**rug–**D**rug **I**nteraction Detection (CNN 기반 약물 병용금기 탐지)

> 약 이미지를 보고 **어떤 약인지 알아낸 뒤, 함께 먹으면 안 되는 조합(병용금기)인지 알려 주는** 딥러닝(CNN) 프로젝트입니다.

## 1. 소개

여러 약을 함께 먹을 때, 어떤 조합은 심각한 부작용을 일으킬 수 있습니다. 하지만 약 이름을 모르면 병용금기를 확인하기 어렵습니다.

## 2. 목표

약 이미지만으로 약을 알아보고, 그 성분을 병용금기 데이터베이스와 대조해 위험한 조합을 알려 주는 파이프라인을 만듭니다.

## 3. 구현 과정

1. **이미지 준비**: 여러 약을 함께 찍은 사진에서 약 하나하나를 잘라 냈습니다.
2. **사진 단위로 데이터 나누기**: 같은 사진에서 나온 약이 학습과 시험에 동시에 들어가지 않도록 사진 단위로 나눴습니다.
3. **CNN 설계와 학습**: 약 100종을 구분하는 CNN을 직접 설계해 PyTorch로 학습했습니다.
4. **병용금기 확인**: 분류된 약을 성분명으로 바꾸고, 병용금기 데이터베이스(1,628쌍)와 대조했습니다.
5. **모델 들여다보기**: 각 층이 약 이미지에서 무엇을 보는지 feature map으로 시각화했습니다.

## 4. 결과

![학습·검증 손실과 정확도 곡선](output/loss_curve.png)

<img src="output/report_assets/chart_contraindication_network.png" width="460" alt="데이터셋에서 찾아낸 병용금기 조합"/>

- 약 100종을 구분하는 CNN과, 분류부터 병용금기 경고까지 이어지는 파이프라인을 완성했습니다.
- 데이터셋 안에서 실제로 함께 먹으면 위험한 조합을 찾아냈습니다 (예: rasagiline과 tramadol, 세로토닌 증후군 위험).
- 성분 이름 매칭 방식을 개선해 병용금기를 더 정확하게 찾도록 했습니다.

## 5. 고찰

Feature map을 보며 CNN의 앞쪽 층은 윤곽·색 같은 단순한 특징을, 뒤쪽 층은 각인·모양 같은 약 고유의 특징을 본다는 것을 확인했습니다. 또 데이터를 사진 단위로 나누는 것처럼, **모델이 "커닝"하지 못하게 하는 설계**가 정확도 숫자만큼 중요하다는 것을 배웠습니다.

한계도 있습니다. 학습한 100종 안에는 병용금기 조합이 2쌍뿐이어서 경고 기능을 시험할 수 있는 경우가 적었고, 약 이미지는 데이터셋 라벨의 위치 정보로 잘라 냈기 때문에 실제 사진에 쓰려면 약을 자동으로 찾아내는 단계가 더 필요합니다. 이를 통해 **분류 모델 하나가 아니라, 사진을 찍는 순간부터 경고까지 이어지는 전체 흐름**을 설계해야 실제로 쓸 수 있는 서비스가 된다는 것을 배웠습니다.

<details>
<summary>실행 방법</summary>

```bash
pip install torch torchvision matplotlib pillow openpyxl scikit-learn
python src/main.py preprocess   # 약 이미지 잘라내기
python src/main.py split        # 사진 단위 학습/검증/시험 분할
python src/main.py train        # 학습
python src/main.py predict --images drug1.png drug2.png   # 분류 + 병용금기 확인
```
</details>

📄 [docs/](docs/) (계획서, 기술 가이드, 최종 보고서, 발표 자료) · 도구: Python, PyTorch

## 참고문헌

- Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*.
- Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*.
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Lin, T.-Y. et al. (2017). Focal Loss for Dense Object Detection. *ICCV*.
