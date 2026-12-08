-- Before Shanghai-local parsing was added, naive Eastmoney timestamps were
-- incorrectly interpreted as UTC. Correct only rows that became future-dated
-- relative to their fetch time; preserve all other source timestamps.
UPDATE public.stock_intel
SET published_at = published_at - INTERVAL '8 hours'
WHERE source IN ('eastmoney_news', 'eastmoney_search')
  AND published_at IS NOT NULL
  AND fetched_at IS NOT NULL
  AND published_at > fetched_at;
