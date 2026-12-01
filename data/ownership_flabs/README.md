FantasyLabs contest-ownership exports (console snippet, one file per slate).

These list one DraftKings roster slot per player, not the player's total
ownership. DK's own contest CSV lists a player once per slot he was drafted
into (Jalen Suggs 11-20: PG 24.97%, G 11.74%, UTIL 2.39%; total 39.1%), and
FantasyLabs keeps one of those rows. NBA files therefore sum to about 400%
instead of 800% and understate chalk most. NHL files sum to about 800% of
900% (the UTIL slot), so they are closer but still biased. For ownership
levels, DK contest-standings CSVs (data/contests/) are the ground truth.
