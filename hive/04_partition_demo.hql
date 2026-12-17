-- Shows partition pruning: the 12-month query only reads years_back=0.
EXPLAIN DEPENDENCY
SELECT COUNT(*) FROM curated.bureau_balance WHERE years_back = 0 AND dpd_bucket > 0;
SHOW PARTITIONS curated.bureau_balance;
