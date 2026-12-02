# 1주차 개발 기록

## 정우혁: YOLO 개발 환경 구축 및 기본 탐지 테스트

### 작업 내용
- Python, PyTorch, Ultralytics 기반 YOLO11 개발 환경 구축
- CUDA 및 NVIDIA RTX 3060 GPU 정상 작동 확인
- `detection/test_detection.py`를 활용한 기본 객체 탐지 테스트
- `requirements.txt`, `.gitignore`, `scripts/setup.ps1` 작성 및 설정
- GitHub 작업 브랜치 생성 및 Pull Request 제출

### 테스트 결과
- GPU 기반 YOLO11n 객체 탐지 정상 실행
- 테스트 이미지에서 사람 4명, 버스 1명(1대) 탐지 확인
- PR #1을 통해 개발 환경 구축 코드 병합

### GitHub 협업
- `feat/yolo-setup` 브랜치에서 YOLO 개발 환경 및 테스트 코드 작성
- `requirements.txt`, `.gitignore`, `scripts/setup.ps1` 등 환경 설정 파일 추가
- PR #1을 통해 YOLO11 개발 환경 구축 및 기본 객체 탐지 기능 제출