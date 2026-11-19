-- Two trigger sounds from the gold_2 relabel (2026-11-19): on 206 clips Alosh typed under "something else",
-- 6 times a comb or a deck of cards riffled fast near the mic, and 7 times fingers flicked or snapped close to it
-- ("fillipping", "clock-it"). Neither fits an existing label. Sex sounds he noted (slapping, wet sounds, vibrator,
-- gagging) are on the menu already in NSFW. Both new ones are triggers, so guests see them too.

insert into public.label_options (key, grp, hint, sort, title) values
  ('comb riffling', 'Triggers', 'a comb''s teeth or a deck of cards riffled fast near the mic: a quick, ratchety flutter', 35, null),
  ('finger flicking', 'Triggers', 'fingers flicked or snapped close to the mic: sharp little clicks, often in a fast run', 36, null);

-- serve clips that promise them first, like the October additions
insert into private.thin_classes (label) values ('comb riffling'), ('finger flicking') on conflict do nothing;
insert into private.new_labels (label) values ('comb riffling'), ('finger flicking') on conflict do nothing;
