# AI 기반 음영 구간 UWB 거리 측정(ranging) 보정 (실내 UWB 데이터셋)

목표: 음영(NLOS) 구간에서 뉴럴넷으로 UWB 거리 측정 오차를 줄인다. 과제 목표는 음영 구간 오차 30 cm 이하.

## 데이터
- 실내 UWB Positioning and Tracking Data Set (`26expertSystem/code/data/data_set/raw_data`): DW1000, 환경 4개, 앵커 8개, 채널 6개, 태그 지점당 31회 반복. 측정마다 CIR(1,016탭), NLOS 라벨, 태그·앵커 좌표가 있다.
- 실제 거리 = 측정 행에 적힌 태그·앵커 좌표의 3D 거리(`walking_path.csv` 좌표는 최대 0.19 m 달라 쓰지 않음). 거리 ≤ 0(측정 실패)은 뺀다.
- 원시 거리에는 채널별 안테나 지연 편향이 남아 있다(LOS 중앙값 ch1 −0.3 m ~ ch7 −0.9 m, 환경과 무관).

## 방법
- `model.py` UWBNet: 측정 1개마다 첫 도착 경로(FP_INDEX) 주변 CIR 64탭(|h|, Re, Im; 창 최대값으로 나눔) → 1D CNN, 스칼라 특징 18개(거리, RSS, RSS_FP, FP 진폭, 잡음, RXPACC, 채널) → MLP. 출력: NLOS logit, 거리 오차 Δd, log σ². 파라미터 66k.
- 손실: BCE(NLOS) + 가우시안 NLL(오차 | Δd, σ²). 회귀 목표의 |오차|는 3 m로 자름.
- 보정 거리 = 측정 거리 − Δd. 시드 여러 개면 Δd를 평균(앙상블).

## 평가
- 환경 하나를 빼고 나머지 3개로 학습(leave-one-environment-out). 학습 환경의 태그 지점 15 %로 early stopping. 시험 환경은 학습·모델 선택에 쓰지 않는다.
- 지표: |보정 거리 − 실제 거리|의 중앙값, RMSE, p90, 30 cm / 20 cm 이내 비율. NLOS(음영) / LOS / 전체로 나눠 보고.
- 비교: raw(원시), cal(학습 환경의 채널별 LOS 편향 보정), mlp(CIR 없이 스칼라만), cnn(제안), +gate(망이 LOS라 하면 cal, NLOS라 하면 망 보정).

## 실행
```
python prepare_indoor.py                 # prepared/<env>.npz
python train.py --run cnn --seeds 0 1 2  # 제안 (CIR CNN + 스칼라)
python train.py --run mlp --no-cir       # 비교 (스칼라만)
python evaluate.py --runs cnn mlp        # runs/cnn/ranging_summary.csv
```
