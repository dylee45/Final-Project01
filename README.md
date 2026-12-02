# 휠체어 사용자를 위한 경사로 탐지 및 통행 조건 분석

## 1. 프로젝트 소개

본 프로젝트는 휠체어 사용자의 이동 편의성 향상을 위해 사진 속 경사로와 주변 환경을 분석하고, 통행 조건을 지도에 시각화하는 프로그램.

YOLO Object Detection과 Segmentation을 활용하여 경사로 및 계단을 탐지하고, Depth Anything V2를 활용하여 경사각을 추정.

모델 설정 및 GPS 위치 정보 추출을 자동화하여 사용자가 복잡한 설정 없이 사진을 업로드하고 분석할 수 있도록 구현.

## 2. 주요 기능

- YOLO 기반 경사로 및 계단 탐지
- Detection과 Segmentation을 활용한 경사면 및 기준 바닥 분석
- 중복 경사로 탐지 제거 및 분할 마스크 병합
- Depth Anything V2 기반 경사각 자동 추정
- 경사각 및 주변 환경을 활용한 통행 조건 분석
- 모델 경로 및 분석 설정 자동화
- EXIF 기반 GPS 위치 정보 자동 추출
- Streamlit 기반 GUI 및 지도 시각화

## 3. 프로그램 동작 과정

1. 사용자 사진 업로드
2. YOLO 기반 객체 탐지 및 영역 분할
3. 깊이 추정 및 3D 평면 분석
4. 경사각 자동 추정
5. 경사 기준 및 주변 환경을 활용한 통행 조건 분석
6. 사진의 GPS 위치 정보 추출
7. 지도에 분석 결과 표시

## 4. 개발 환경

| 구분 | 사용 기술 |
| --- | --- |
| Language | Python |
| Object Detection | YOLO11n |
| Segmentation | YOLO Segmentation |
| Depth Estimation | Depth Anything V2 Metric Outdoor Small |
| Deep Learning | PyTorch |
| Dataset | Roboflow |
| GUI | Streamlit |
| Map | Folium, OpenStreetMap |
| Image Processing | Pillow |
| Numerical Computing | NumPy |
| Version Control | Git, GitHub, SourceTree |

## 5. 실행 방법

### 가상환경 생성 및 활성화

프로젝트 최상위 폴더에서 다음 명령어를 실행.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 라이브러리 설치

```bash
python -m pip install -r requirements.txt
```

### GUI 실행

```bash
python -m streamlit run gui_map/app.py
```

### 프로그램 사용 방법

1. 분석할 경사로 사진을 업로드합니다.
2. 사진 분석 실행 버튼을 누릅니다.
3. 객체 탐지 결과와 추정 경사각을 확인합니다.
4. 사진에서 추출된 GPS 위치 정보를 확인합니다.
5. 지도에 분석 결과를 표시합니다.

- GPS 정보가 없는 사진은 촬영 위치를 직접 지정해야 합니다.

## 6. 팀원 및 역할

| 팀원 | 주요 담당 업무 |
| --- | --- |
| 이도영 | YOLO 초기 개발, 통행 판단 로직 구현, 모델 설정 및 GPS 자동화 |
| 정우혁 | YOLO 모델 학습 및 성능 개선, Detection·Segmentation 통합 및 후처리 |
| 정다인 | GUI 및 지도 구현, 깊이 기반 경사각 추정 및 개선 |

## 7. 주차별 개발 기록

팀원별 세부 작업 내용, 테스트 결과 및 GitHub 협업 기록은 아래 문서에서 확인할 수 있습니다.

| 주차 | 주요 개발 내용 | 상세 기록 |
| --- | --- | --- |
| 1주차 | 개발 환경 구축, 초기 모델 학습 및 GUI 구현 | [1주차 개발 기록](docs/week01.md) |
| 2주차 | 모델 학습 및 성능 개선, 경사각 추정 구현 | [2주차 개발 기록](docs/week02.md) |
| 3주차 | 통행 판단 로직, 통합 탐지 및 자동 경사각 추정 | [3주차 개발 기록](docs/week03.md) |
| 4주차 | 사용자 입력 자동화, 실제 사진 검증 및 최종 통합 | [4주차 개발 기록](docs/week04.md) |

## 8. GitHub 및 데이터 관리

- 기능별 브랜치에서 개발 후 Pull Request를 통한 코드 검토 및 통합
- `main` 브랜치에서 최종 프로젝트 관리
- `feat/integration` 브랜치에서 기능 통합 및 테스트
- 소스 코드 및 개발 문서는 GitHub에서 관리
- 학습 데이터셋은 Roboflow 및 로컬 환경에서 관리

## 9. 한계점 및 개선 방향

- 촬영 환경에 따라 객체 탐지 과정에서 오탐과 미탐이 발생할 수 있음.
- 사진의 촬영 구도, 카메라 화각 및 기준 바닥의 상태에 따라 경사각 추정 오차가 발생할 수 있음.
- 향후 데이터셋 보강 및 실측값 비교를 통해 탐지 정확도와 경사각 추정 성능을 개선할 수 있음.