# DraftKings salary exports

When DraftKings refuses GitHub's runners (403), a board can still be built from
the salary file you download yourself:

1. On DraftKings, open any contest of the slate -> **Export to CSV** (or Lineups
   -> Upload -> the slate -> Download template). You get `DKSalaries.csv`.
2. Upload it to the matching folder here: `nba/`, `nhl/` or `nfl/` (GitHub: Add
   file -> Upload files -> commit to main).
3. The sport's publish run starts on its own and the slate appears on the page
   in about 15-20 minutes. Showdown exports (CPT rows) build showdown boards.

Optional: name it `DKSalaries_<draft group>.csv` (the number in the contest's
URL, `draftGroupId=`) to keep DraftKings' own id. Old files can stay; slates
that have locked are ignored.
