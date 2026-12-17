#!/usr/bin/env bash
# Load CSVs into HDFS, build raw -> curated -> features in Hive, export the
# feature table to data/features/applicant_features.csv.
#   scripts/hive_pipeline.sh data/raw        (Home Credit from Kaggle)
#   scripts/hive_pipeline.sh data/sample     (synthetic, for CI)
set -euo pipefail
DATA_DIR=${1:-data/raw}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMPOSE="docker compose -f $ROOT/infra/docker-compose.yml"
BEELINE="$COMPOSE exec -T hiveserver2 beeline -u jdbc:hive2://localhost:10000/ --silent=true --showWarnings=false"
TABLES="application_train bureau bureau_balance previous_application installments_payments"

echo "== waiting for HDFS and HiveServer2"
for i in $(seq 1 60); do
  report=$($COMPOSE exec -T namenode hdfs dfsadmin -report 2>/dev/null || true)
  [[ "$report" == *"Live datanodes (1)"* ]] && break
  sleep 5
done
for i in $(seq 1 60); do
  $BEELINE -e "select 1" >/dev/null 2>&1 && break
  sleep 5
done

echo "== copying $DATA_DIR to HDFS"
for t in $TABLES; do
  $COMPOSE exec -T namenode hdfs dfs -mkdir -p /risklens/raw/$t
  $COMPOSE exec -T namenode hdfs dfs -put -f /mnt/risklens/$DATA_DIR/$t.csv /risklens/raw/$t/
done

mkdir -p "$ROOT/hive/generated" "$ROOT/data/features"
python "$ROOT/scripts/gen_raw_ddl.py" "$ROOT/$DATA_DIR" > "$ROOT/hive/generated/01_raw.hql"

for f in generated/01_raw.hql 02_curated.hql 03_features.hql; do
  echo "== running hive/$f"
  start=$(date +%s)
  $BEELINE -f /mnt/risklens/hive/$f > /dev/null
  echo "   $(( $(date +%s) - start ))s"
done

echo "== exporting features"
$BEELINE --outputformat=csv2 -e "SELECT * FROM features.applicant_features" \
  | grep -v -E '^(SLF4J|WARN)' > "$ROOT/data/features/applicant_features.csv"
$BEELINE --outputformat=csv2 -f /mnt/risklens/hive/04_partition_demo.hql \
  | grep -v -E '^(SLF4J|WARN)' > "$ROOT/data/features/partition_demo.txt" || true
wc -l "$ROOT/data/features/applicant_features.csv"
