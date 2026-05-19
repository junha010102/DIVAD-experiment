# DIVAD 실험 프롬프트 로그

**작성일:** 2026-05-19  
**도구:** Anthropic Claude Code (v2.1.144, Sonnet 4.6)  
**실험:** DIVAD (Training-Free Zero-Shot Visual Anomaly Localization via Diffusion Inversion)  
**환경:** Elice Cloud 서버 (Ubuntu Linux, NVIDIA T4 GPU)

---

## 실험 개요

Claude Code를 활용하여 DIVAD 공개 구현체를 Elice Cloud 서버에서 실행하고,  
MVTec-AD 데이터셋 Bottle 카테고리에 대한 이상 탐지 성능을 평가하였다.  
아래는 실험 전 과정에서 Claude Code에 입력한 프롬프트 로그이다.

---

## 프롬프트 로그

### [명령 1] 레포지토리 클론

```
DIVAD GitHub 레포 클론해줘
https://github.com/giddyyupp/DIVAD
```

**Claude Code 실행 내용:**
- `git clone https://github.com/giddyyupp/DIVAD` 실행
- 레포지토리 구조 분석 (ddim_inversion.py, test.py, requirements.txt 등 확인)

---

### [명령 2] Stable Diffusion 1.5 모델 다운로드

```
SD 1.5 모델을 hf-mirror.com에서 다운로드해줘
```

**Claude Code 실행 내용:**
- `git clone https://hf-mirror.com/stable-diffusion-v1-5/stable-diffusion-v1-5` 시도
- LFS 포인터만 존재함을 확인 후 wget 스크립트(`download_sd15.sh`) 작성
- 실제 가중치 파일(fp16) 약 2GB 다운로드 완료

---

### [명령 3] 코드 수정 - SD 1.5 로컬 경로 적용

```
ddim_inversion.py를 로컬 SD 1.5 모델 경로로 수정해줘
```

**Claude Code 실행 내용:**
- `ddim_inversion.py` 수정: `LOCAL_SD15` 경로 변수 추가
- `torch_dtype=torch.float16`, `variant="fp16"` 옵션 추가
- `safety_checker=None` 옵션 추가 (LFS 포인터 파일 로딩 오류 해결)

---

### [명령 4] 파이프라인 테스트 (합성 데이터)

```
합성 데이터로 전체 파이프라인을 먼저 테스트해봐
```

**Claude Code 실행 내용:**
- 합성 이미지(3개 정상 + 3개 이상)로 ddim_inversion.py 실행
- float32/float16 dtype 불일치 오류 발견 및 수정
  - `pipe.vae.encode(... .to(device, dtype=pipe.vae.dtype) ...)`
- opencv 충돌 오류 해결: `opencv-python-headless==4.8.1.78` 재설치
- 전체 파이프라인 오류 없이 완료 확인

---

### [명령 5] MVTec-AD 데이터셋 다운로드

```
구글 드라이브에 올라가 있어
https://drive.google.com/file/d/1IGvRpFrsL3EhlC8ZP_3Be9dOQfWdVCc1/view?usp=drive_link
```

**Claude Code 실행 내용:**
- `gdown`으로 Google Drive에서 MVTec-AD 데이터셋(5.26GB) 다운로드
- XZ 압축 형식 감지 후 `tar -xJf`로 압축 해제
- 15개 카테고리, 6,612개 이미지 준비 완료

---

### [명령 6] 전체 데이터셋 실행 → Bottle 카테고리로 변경

```
전체 카테고리 다 하지말고 bottle 카테고리만 진행하자
```

**Claude Code 실행 내용:**
- 전체 데이터셋 실행 중이던 프로세스 종료 (`pkill`)
- `ddim_inversion.py`에 `--category` 인자 추가 (코드 수정)
- `test.py`에도 동일하게 `--category` 인자 추가 (코드 수정)
- Bottle 카테고리(83개 이미지)만 실행하도록 재시작

---

### [명령 7] 진행 상황 모니터링

```
지금 얼만큼 진행 됐어?
```

```
퍼센트 띄워줘
```

**Claude Code 실행 내용:**
- `find` 명령으로 완료된 이미지 수 카운트
- Python으로 진행률(%) 및 남은 시간 계산하여 출력
- 실시간 모니터링: 10/83 (12%) → 41/83 (49%) → 50/83 (60%) → 83/83 (100%) 완료

---

### [명령 8] Step 2 평가 실행

```
둘다 bottle 카테고리만 실행해주고 완료되면 평가 결과 보여줘
```

**Claude Code 실행 내용:**
- Step 1 완료 감지 후 자동으로 `test.py` 실행
- DINO (ViT-S/8) 가중치 자동 다운로드 및 이상 탐지 평가 완료
- 실행 명령:

```bash
# Step 1: DDIM Inversion
python3 ddim_inversion.py \
    --data_set mvtec \
    --data_path /home/elicer/data/mvtec_anomaly_detection \
    --save_inverted_image \
    --nis 50 \
    --inf_step 100 \
    --ss 40 \
    --sd_version 15 \
    --category bottle

# Step 2: 이상 탐지 평가
python3 test.py \
    --data_set mvtec \
    --data_path /home/elicer/data/mvtec_anomaly_detection \
    --use_dino \
    --dino_version v1s8 \
    --save_visuals \
    --res_dir /home/elicer/DIVAD/results_bottle \
    --input_dir /home/elicer/DIVAD/mvtec_ddim_inversion_results_sd15_ss40_is100_nis50 \
    --category bottle
```

---

## 최종 실험 결과

| 지표 | 값 | 설명 |
|------|-----|------|
| Image AUC (max) | 92.1% | 이미지 수준 이상 탐지 |
| Pixel AUC | 92.9% | 픽셀 수준 이상 위치 탐지 |
| PRO | 83.4% | 영역별 overlap 정확도 |
| AP (pixel) | 62.5% | 픽셀 수준 Average Precision |
| AP (image) | 97.8% | 이미지 수준 Average Precision |
| F1-max (pixel) | 58.8% | 픽셀 수준 최대 F1 |
| F1-max (image) | 92.4% | 이미지 수준 최대 F1 |

논문 MVTec-AD 전체 평균(Image AUC 75.9%, Pixel AUC 88.0%) 대비  
Bottle 카테고리는 전반적으로 논문 수치를 상회하는 결과를 얻었다.

---

## 코드 수정 사항 요약

| 파일 | 수정 내용 |
|------|-----------|
| `ddim_inversion.py` | SD 1.5 로컬 경로 적용, fp16 dtype 수정, safety_checker 제거, `--category` 인자 추가 |
| `test.py` | `--category` 인자 추가 |
| `download_sd15.sh` | SD 1.5 가중치 다운로드 스크립트 (신규 생성) |

---

*본 프롬프트 로그는 Claude Code 세션 로그를 기반으로 작성되었습니다.*  
*작성자: 박준하 | AIFactoryLab, 성균관대학교 스마트팩토리융합학과*
