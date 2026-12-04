# OpenBMI 운동 심상(MI) 뇌파 Cross-session 분류

> CONI Lab 학부연구생 과제 (2026)

같은 사람이라도 **측정한 날(세션)이 바뀌면 뇌파 분류 성능이 떨어지는 문제**를 다룬 코드입니다.
Session 1으로 학습하고 Session 2로 평가하는 조건에서, 데이터 증강과 도메인 적응을 붙여 성능을 높여 보았습니다.

## 데이터

- **OpenBMI** (Lee et al., *GigaScience* 2019) 공개 데이터, 54명, 왼손/오른손 운동 심상
- `src/openbmi_pipeline.py` 가 GigaDB에서 `.mat` 파일을 직접 내려받습니다 (저장소에는 데이터 없음)

## 전처리

1000 Hz → 100 Hz 다운샘플링 → 60 Hz notch → 8–30 Hz band-pass → 운동 영역 20채널 선택 → 1.0–3.5 s epoch

## 실험 구성

| 단계 | 내용 | 파일 |
|---|---|---|
| Baseline | CSP+LDA, Random Forest / ShallowConvNet, EEGNet, EEG-TCNet | `baseline_ml.py`, `baseline_dl.py` |
| 클래스 균형 확인 | 왼손/오른손 recall 차이 확인 | `class_balance_check.py`, `baseline_ml_class_balance.py` |
| 방법 A | 데이터 증강 + 클래스별 특징 중심 정렬(center alignment) | `domain_adaptation.py`, `proposed_model.py`, `run_full_pipeline.py` |
| 방법 B | 좌우 반전·구간 재조합 증강 + Wasserstein 적대 학습 + 중심 정렬 (CKRLNet, Guo et al. 2025 참고) | `ckrlnet_augment.py`, `wasserstein_da.py`, `proposed_model_ckrlnet.py`, `grid_search_ckrlnet.py` |
| 앙상블 | 두 방법의 확률 soft voting | `ensemble_soft_voting.py` |

## 결과 (54명, Session 1 → Session 2)

| 구성 | Accuracy |
|---|---|
| Baseline (ShallowConvNet, 증강 없음) | 64.5% |
| + 증강만 | 67.7% |
| + 도메인 적응만 | 64.4% |
| 방법 A (증강 + 도메인 적응) | 68.5% |
| 방법 B | 70.65% |

- 증강만 / 도메인 적응만으로는 효과가 작았고, 둘을 같이 썼을 때 성능이 올랐습니다.
- 피험자별 정확도 편차가 컸습니다(44%~99%). MI 연구에서 말하는 BCI illiteracy 현상과 비슷합니다.

## 하면서 배운 점

- 처음에 일부 피험자로만 돌렸을 때 74.6%가 나왔지만, 54명 전체로 다시 돌리니 baseline 수준으로 떨어졌습니다. 그 뒤로는 하이퍼파라미터를 항상 전체 피험자로 확인했습니다.
- 결과 CSV 파일명에 실험 조건이 빠져 있어서 이전 결과를 재사용하는 버그가 있었고, 파일명에 모든 조건(λ, epoch, fold 등)을 넣도록 고쳤습니다.
- PyTorch가 CPU 버전으로 깔려 있던 것을 찾아 GPU 버전으로 바꿨고, 전체 실험 시간이 약 1/7로 줄었습니다.

## 실행 예시

```bash
python src/openbmi_pipeline.py --help        # 다운로드 + 전처리 + 캐시 저장
python src/baseline_dl.py --help
python src/proposed_model_ckrlnet.py --cache-dir ./cache --subjects all
```

## 환경

Python · NumPy · SciPy · scikit-learn · PyTorch · braindecode · MNE
