Full run on Home Credit in Docker (single-node HDFS + HiveServer2, Tez local mode, 8 GB heap, 4 vCPU):
`scripts/hive_pipeline.sh data/raw` took 8 min 30 s end to end.

| step | time |
|---|---|
| raw external tables (1.7 GB of CSV on HDFS) | 4 s |
| curated: typed ORC, 5 partitioned tables, 44.6 M rows (338 MB) | 271 s |
| features: 4 aggregate tables + 307,511-row applicant table | 165 s |

Rows in the curated layer: bureau_balance 27,299,925; installments 13,605,401; bureau 1,716,428;
previous_application 1,670,214; applicant 307,511. ORC stores the 1.7 GB of CSV in 338 MB.

Partition pruning: the 12-month delinquency query reads only `bureau_balance/years_back=0`
(7,094,766 of 27,299,925 rows, 26%), as `EXPLAIN DEPENDENCY` shows in [`reports/partition_demo.txt`](reports/partition_demo.txt).
