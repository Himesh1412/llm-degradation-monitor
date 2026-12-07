# Dataset card: LLM service telemetry (450 days x 4 topic groups)

One row per day per topic group. Window = one day. Days 0-149 are the healthy training period.

## Columns (telemetry.csv)

| column | meaning |
|---|---|
| window, date, weekday | day index, calendar date (day 0 = Monday 2025-01-06), weekday |
| group | billing, login, privacy or shipping |
| requests, load_ratio | questions served that day; requests relative to a typical weekday for the group |
| relevance | how well the retrieved passages matched the questions (0-1, higher is better) |
| length | average answer length in tokens |
| latency | average response time in seconds |
| cost | average cost per answer (arbitrary units, tracks tokens) |
| wording | how far the day's question wording sits from the group's usual wording (context signal) |

## Patterns built in

- Weekly rhythm: weekends carry roughly half the traffic, and shorter, more casual questions; each group has its own weekday profile.
- Latency follows traffic load, so busy days are slower and quiet days faster.
- Fewer requests means a noisier daily average (weekends, the holiday week).
- Slow annual drift in traffic and relevance, and day-to-day carry-over (autocorrelated noise).
- Cost tracks answer length, so the two move together.
- Natural coupling: when question wording drifts, relevance dips slightly.
- Recurring month-end billing surge (billing traffic x1.6, wording shifts), also present in the training period.
- About 0.4% of readings are one-day logging glitches (large outliers) that are not events.
- Benign events that look alarming but are not faults: traffic surge, one-day maintenance, holiday week, product launch.
- Real failures that start, spread, get fixed, and recover: model swap, stale index, canary rollout, combined fault.
- Overlap: a product launch (login) runs during a stale-index failure (privacy).

## Events (events.csv, canonical dataset)

| id | kind | cause | groups | days | shape | note |
|---|---|---|---|---|---|---|
| B1 | benign | traffic | all | 175-181 | abrupt | flash-sale traffic surge: requests x2.2, latency rises with load |
| B2 | benign | maintenance | all | 210-210 | abrupt | one-day planned maintenance: latency x3 in every group |
| F1 | failure | model | all | 235-249 | abrupt | vendor swaps the model behind the API (answers get longer and pricier); rolled back after 15 days |
| B3 | benign | holiday | all | 260-266 | abrupt | holiday week: traffic x0.4, so every daily number is noisier |
| F2 | failure | retrieval | privacy | 280-339 | ramp | knowledge base goes stale: relevance decays over 40 days until the index is rebuilt |
| B4 | benign | input | login | 300-330 | ramp | product launch: customers ask new kinds of questions, wording shifts for a month |
| F3 | failure | model | all | 360-394 | ramp | canary rollout of a terser model: share of traffic ramps up over 20 days, then rolled back |
| F4 | failure | model+retrieval | shipping | 415-440 | abrupt | prompt change (longer answers, same bill) while the shipping index is stale at the same time |
| M06 | benign | input | billing | 172-175 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M07 | benign | input | billing | 202-206 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M08 | benign | input | billing | 233-237 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M09 | benign | input | billing | 264-267 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M10 | benign | input | billing | 294-298 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M11 | benign | input | billing | 325-328 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M12 | benign | input | billing | 355-359 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M13 | benign | input | billing | 386-390 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M14 | benign | input | billing | 417-418 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |
| M15 | benign | input | billing | 445-449 | abrupt | month-end billing questions: billing traffic x1.6 and wording shifts |

Month-end surges M01.. recur on the last days of every month; those before day 150 sit in the training period.

Variants 1-10 (development) and 11-30 (held out): the same story with start dates moved by up to 4 days, sizes scaled 0.7-1.3, and the affected groups reshuffled, each with its own noise. Variants 11-30 were not looked at while the monitor was being developed.

Rows in telemetry.csv: 1800
