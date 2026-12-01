# US Stock 3D Map

트리맵의 대안으로, 미국 대형주를 3D 공간에 배치해 "여러 카테고리에 걸친 기업"과 "시장이 함께 묶어 거래하는 종목"을 보여주는 시각화.

- **뷰 5 (구현됨): 시장 상관관계 맵** — 시장(SPY) 요인을 뺀 잔차 수익률의 상관관계로 종목을 3D에 배치
- **뷰 1 (예정): 사업구조 앵커 맵** — 카테고리 앵커 + 매출 비중으로 배치 (카테고리 설계 중)

## 구조

```
universe.csv                  종목 목록 (나스닥 100 + S&P 500 상위, 약 167개)
pipeline/build.py             데이터 수집 → 잔차 상관 → UMAP 3D → 전날 좌표에 정렬 → JSON
.github/workflows/daily.yml   평일 22:30 UTC(07:30 KST) 자동 실행 후 데이터 커밋
docs/index.html               three.js 뷰어 (GitHub Pages로 서빙)
docs/data/latest.json         최신 데이터
docs/data/history/*.json      날짜별 스냅샷
```

## 계산 방식

1. 최근 약 400일 수정종가를 yfinance로 받아 로그 수익률 계산
2. 최근 90 거래일에서 종목별 SPY 베타를 추정해 시장 요인 제거
3. 잔차 상관계수 ρ → 거리 `sqrt(2(1-ρ))`
4. UMAP(3차원, precomputed) 임베딩 → 전날 좌표에 Procrustes 정렬해 화면이 튀지 않게 함
5. 평균 연결 계층 군집으로 시장 그룹 14개, 종목별 상관 상위 5개 저장

`WINDOW`, `N_CLUSTERS` 등은 `pipeline/build.py` 상단에서 조정.

## 실행

```bash
pip install -r requirements.txt
python pipeline/build.py              # 실제 데이터
python pipeline/build.py --synthetic  # 오프라인 테스트용 가상 데이터
cd docs && python -m http.server      # http://localhost:8000 에서 뷰어 확인
```

## 뷰어

- 크기: 시가총액 / 색: 1일·5일 등락률(±3% 기준) 또는 시장 그룹
- 종목에 마우스를 올리면 정보와 상관 상위 5개 종목이 선으로 연결됨, 클릭하면 고정
- 티커 검색 후 Enter로 이동

## 참고

- yfinance는 비공식 API라 가끔 실패할 수 있음. 실패한 종목은 자동으로 빠짐
- 휴장일에는 새 거래일이 없으므로 데이터를 다시 쓰지 않음
