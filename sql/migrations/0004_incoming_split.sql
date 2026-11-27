-- PRD 11: simulated Airflow batches are tagged with their own split value.
ALTER TABLE reviews DROP CONSTRAINT IF EXISTS reviews_split_check;
ALTER TABLE reviews ADD CONSTRAINT reviews_split_check
  CHECK (split IN ('train', 'val', 'test', 'incoming'));
