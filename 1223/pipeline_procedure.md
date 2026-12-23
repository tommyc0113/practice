# pipeline.py 절차지향 정리

8교시 통합 ETL. 1~7교시 모듈을 `run_pipeline()`이 순서대로 호출한다.

## 1. 함수 구성

| 함수 | 역할 | 호출 시점 |
|---|---|---|
| `run_pipeline(config, out, report, offline=False)` | 전체 절차 실행 | 시작점 |
| `export_review(out, rows, config, audit, quality, model_key)` | 전달 파일 생성 | 마지막 [08] |
| `verify_export(folder)` | 전달 파일 검사 | `export_review` 안에서 1회, 이후 1회 더 |

## 2. 전체 흐름

```mermaid
flowchart TD
    A[모듈 로드] --> B["01 입력 검사·데이터 준비·증분 계획"]
    B --> C{offline?}
    C -- 예 --> D["파일 기반 품질보고 후 종료 (offline_only)"]
    C -- 아니오 --> E["02 DB 스키마"]
    E --> F["03 관계형 적재"]
    F --> G["04 E5 로드·미리보기"]
    G --> H["05 벡터 적재·검색"]
    H --> I["06 증분·재실행 검사"]
    I --> J["07 품질검사·롤백 시험"]
    J --> K["입력 변경 재확인"]
    K --> L["08 Export·검증"]
    L --> M["completed 기록, report 반환"]
```

## 3. run_pipeline() 단계별 절차

### 준비: 모듈 연결

| 변수 | 모듈 |
|---|---|
| `ex` | 1 extractor |
| `sm` | 2 schema_manager |
| `tr`, `loader` | 3 transformer, relational_loader |
| `enc` | 4 embedding |
| `vec` | 5 vector_loader |
| `inc` | 6 incremental_loader |
| `val` | 7 validator |

### [01] 입력 검사
1. `ex.audit_inputs()`로 입력 파일을 검사한다.
2. `tr.prepare()`로 `rows`, `audit`를 만들고 `input_audit.json`에 저장한다.
3. `inc.plan_incremental()`로 증분 계획을 만들고 JSON과 그림으로 저장한다.
4. `offline`이면 `quality_report.json`만 만들고 종료한다. DB·모델·Export는 실행하지 않는다.

### [02] DB 스키마
1. `connect()`로 접속한다. [02]~[07]은 이 접속 안에서 실행한다.
2. `sm.prepare_schema()`를 실행하고 `db_status = connected`로 기록한다.

### [03] 관계형 적재
1. `loader.load_relational()`로 적재한다. (`B-08-01`)
2. `db_status = loaded_review_only`
3. `relational_report.json`, `load_counts.png`를 저장한다.

### [04] 모델과 미리보기
1. `enc.load_model()`로 `model`, `contract`, `key`를 얻는다.
2. `enc.preview()`를 실행하고 `embedding_status = preview_only`로 기록한다.

### [05] 벡터 적재와 검색
1. `vec.load_embeddings()`로 적재한다. (`B-08-02`)
2. `embedding_status = loaded_review_only`, `vector_loading_report.json` 저장
3. `vec.search()`로 검색한다. 질의 기본값은 `How do I configure nginx?`이다.
4. `search_results.json`, `search_distance.png`를 저장한다.

### [06] 증분 처리와 재실행
1. `level`이 `advanced`이면 `change_policy.json`을 저장한다.
2. `inc.isolated_incremental()`로 임시 테이블 증분 실험을 한다.
3. 벡터 지문을 기록한다(`before_vectors`).
4. 관계형과 벡터를 같은 입력으로 다시 적재한다.
5. `inc.assert_replay()`로 신규 0건인지 확인한다.
6. 벡터 지문이 그대로인지 확인한다.
7. `incremental_report.json`을 저장한다.

### [07] 품질검사
1. `val.quality_report()` → `quality_report.json`
2. `val.rollback_probe()` → `transaction_test.json`
3. 검사 결과를 `validation_results.csv`로 저장한다.

### 입력 변경 재확인
`tr.prepare()`를 다시 실행한다. 처음의 `rows`, `audit`와 다르면 Export를 차단한다.

### [08] Export와 종료
1. `export_review()`를 실행하고 `verify_export()`를 한 번 더 호출한다.
2. `status = completed`, `db_status`·`embedding_status = verified_review_only`
3. `quality_status = review_required`, `training_approved = False`
4. `export_dir`, `export_manifest_sha256`를 기록하고 `report`를 반환한다.

## 4. export_review() 절차
1. `technical_complete`가 아니면 중단한다.
2. `export_pending` 폴더를 만든다. 이미 있으면 오류가 난다.
3. Iris가 있으면 `iris_candidate.csv`, `split_groups.csv`를 만든다.
4. 매핑 데이터가 있으면 `mapped_records.jsonl`을 만든다.
5. `bean` 설정이면 `day28` 파일을 만든다.
6. 이미지를 해시 확인 후 복사한다.
7. `dataset_manifest.json`을 작성한다.
8. `verify_export()` 통과 후 폴더명을 `export_review`로 바꾼다.

## 5. verify_export() 검사 순서
1. `review_required`, `training_approved=False` 확인
2. 파일 목록이 있는지, 기대 목록과 같은지 확인
3. Dry Bean이면 학습 열과 `day28` 파일 검사
4. 이미지 수와 실제 파일 목록 확인
5. 파일 해시 대조
6. 행 수 확인 (Dry Bean은 13,611건의 순번과 해시까지)
7. 이미지 해시 대조 후 `True` 반환

## 6. 실패하면
- 오류가 난 지점에서 절차가 멈춘다.
- 이미 commit된 관계형 적재는 DB에 남는다.
- 검증에 실패한 Export는 `export_review`라는 이름을 갖지 않는다.
