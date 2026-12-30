# autograder2 user guide

This guide is for the instructor who runs autograder2. The README shows how to install it and grade the practice class; this guide says what each step does, what the files are, what to check, and what the tool does not catch.

A few words used throughout:

- **Model**: an AI model reached through OpenRouter. Each call to one costs money.
- **Role**: a job a model does. The parser reads the blank; the solver solves each problem and writes the rubric; the checker, a model of another company, solves each problem again; the referee settles a difference between the two solutions; the mapper finds where each answer is on a student's pages; the reader copies down what the student wrote; the second reader, of another company than the reader's, reads again what the reader was unsure of; the grader awards points.
- **Part**: a piece of a problem with its own points, such as 4(b). A problem with no sub-parts is one part. Parts are named Q1, Q4.b and so on.
- **Criterion**: one thing a part's answer must show, worth some points. Criteria are named Q4.b.c1, Q4.b.c2 and so on.
- **Key**: the answers, solutions, criteria and points of every part.
- **Workspace**: the folder that holds everything about one assignment.
- **Flag**: a mark the tool puts on a student's part, on a whole submission, or on a part of the key, when a score needs your eyes.

## The two steps

`autograder2 prepare` writes a key from the blank. `autograder2 grade` grades a class against that key. `autograder2 run` does the one and then the other. For your own classes, run them apart and read the key in between. Each command that can spend money ends with a line saying what it spent.

### Step 1: prepare the key

```
autograder2 prepare practice-set-3.pdf
```

The parser reads each page of the blank and lists its problems, their parts, and what kind of answer each asks for. The solver solves each problem. The checker solves it again on its own, and code compares the two answers; where code cannot compare them, the referee does. Then the solver writes the rubric, and the rubric's self-test grades the key's own solution as if it were a student's: it must earn every point.

The workspace is `practice-set-3.autograder2`, beside the PDF, unless you give `--workspace DIR`. Points:

- Where the blank prints point values, such as "(10 points)" beside a problem or "[4 marks]" beside a part, a new key takes them. A problem's value is its maximum, shared among its parts in proportion to their criteria's points. A part's own value is its maximum, and comes out of its problem's. A part with no printed value on it or on its problem is worth the points of its criteria.
- Where the blank prints none, each part is worth the points of its criteria.
- `--total POINTS` shares a total among all parts, in proportion to their criteria's points. It replaces the printed values.
- `--page-points P1,P2,...` gives each page of the blank its maximum, shared among the parts printed on it. It replaces the printed values.
- `--ignore-printed-points` leaves the printed values out, so that each part is worth the points of its criteria. On a workspace whose key applies printed values, it takes them out again.

Wherever points are shared, they are shared in whole steps of `point_step`, so two parts of equal weight can differ by one step, and a part given a single step scores nothing below half of its criteria's points and all of it from half up.

`prepare` prints the printed values it applied, and one line for each value it left out:

- a value the parser read that the page does not print as one. A number counts as a point value only where "points", "pts" or "marks" follows it, so "[4]" alone is not read. The check reads the PDF's own text; a scanned page has none, and there the check has only the parser's copy of the text to go by;
- a value the parser gave to more problems or parts than the blank prints it for;
- a value that is not a multiple of `point_step`, or that has fewer steps than the parts that share it;
- a problem's value that does not fit the values printed on its own parts. The parts' values are then applied and the problem's is not.

It also prints a line when the blank prints a total for the whole assignment and the key's points do not add up to it; the total itself is never applied. `verification.md` lists the same lines under "Printed points that need a look". A value printed once for several questions, such as "2 points each", is not read. Check the "Total points" lines that `prepare` prints against the blank.

Until you set them, with one of these options or by hand, the points of each part with no printed value are the model's choice. On a workspace that has a key already, `--total` or `--page-points` sets its points, and `--ignore-printed-points` takes printed values out of it; nothing else changes, and no model is called. Printed values are applied only when the key is first written. Afterwards they are the `printed` list of the `points` block at the end of `key.yaml`, where each entry names a problem or part as its `target` and gives its `points`; you can edit that list by hand. `prepare` has no dry run, and its help lists neither `--dry-run` nor `--roster`: `autograder2 run BLANK.pdf SUBMISSIONS --dry-run` estimates both steps, and a roster matters only to grading. A `prepare` that was stopped is run again: the key's Markdown files are written at its end.

### Between the steps: read and correct the key

Read these files in the workspace's `key/` folder before you grade:

- `verification.md`: how each part was checked, both answers, and the referee's reason. Its first lines name the parts that need a look, the printed point values that were left out, and the printed rules the tool does not apply, such as "Answer any two".
- `rubric.md`: each part's criteria and points. A rubric can split one answer into several criteria, so that a correct answer put in other words loses a point. A right answer with no working earns full points unless the blank asks for working, in the question itself or in a printed instruction such as "Show all your work": the criteria for its working then end "or gives the correct final result with no working". If you ask for working some other way, such as in class, delete those words in `key.yaml`. An open question, such as "discuss the advantages of ...", is scored by the number of correct points a student gives, whichever they are: the number the question asks for, or, where it gives none, two of each sort, or three when it asks for one sort only. If you expect more, or one point in particular, change the criteria. Read the file before grading.
- `solutions.md`: the key's solution of each part.
- `key.yaml`: the key itself, the one file you edit.

Each part in `key.yaml` has a `state`:

- `verified`: the two solvers agreed, by code or by the referee, and the rubric passed its self-test.
- `refereed`: the referee had to choose between two different solutions, or found an arithmetic slip in one.
- `unverified`: the referee could not settle it, a call failed, or the rubric failed its self-test. Every student's score on that part is flagged `key_unverified`, so no student can be `final` until you settle it.

To correct the key, edit `key.yaml` in a text editor: an answer, a criterion's wording or points, partial credit, or the policies at the top of the file (`rel_tol`, how far a number may be from the key's, as a share of it: 0.02 is 2%; `require_units`; `penalise_sig_figs`; `carry_forward`, credit for using a wrong earlier result correctly; `point_step`, the smallest step of points). Set the policies before the first grade: a change of any of them grades everything again. Keep `rel_tol` from zero to below 1. An answer that must be exact, such as a sum of money, a year or a rounded value, needs `rel_tol: 0` in its own `answer`, which the solver sets where it sees the need: then neither a near value nor a rounded one matches. For whole numbers with no unit, such as 56 or 1945, a near value never matches: the check says "cannot tell" and the grader decides. On a question with one answer (`multiple_choice`), two entries under `choices` mean that either is right; on a `multiple_select` part a student must mark all of them and no other. Code scores both in full or not at all, so such a part keeps its one criterion. Leave an answer's `unit` empty for a pure number: with a unit written "none" or "dimensionless" the check cannot decide an answer given without one. Write expressions in plain keyboard characters (`pi`, `theta`, `sqrt(3)`): the check cannot read `π` or `θ`. Then check and render it:

```
autograder2 key check --workspace practice-set-3.autograder2
autograder2 key render --workspace practice-set-3.autograder2
```

`autograder2 key check` lists every problem it finds in the file (a `rel_tol` below zero or typed as a percentage, a choice that is not one of the printed options, a part on a page the blank does not have, and more), notes each part changed since it was verified, and then says what to do next. `autograder2 key render` writes `solutions.md` and `rubric.md` again from `key.yaml`. `autograder2 key verify --workspace practice-set-3.autograder2` has the checker, the referee and the self-test check the key as it now stands, and sets each part's `state`; it changes nothing else and costs money. If you have checked a part yourself, you may set its `state` to `verified` by hand: the state is not part of what the grader sees, so nobody is graded again.

Once a class is graded, edit the key in this order: edit `key.yaml`, run `autograder2 key check`, then `autograder2 regrade --dry-run`, then `autograder2 regrade` (see "Reviewing and correcting"). Until the re-grade, `autograder2 report` shows the edited part with no score and its students `incomplete`: that is expected, not damage.

### Step 2: grade the class

```
autograder2 grade submissions --workspace practice-set-3.autograder2
```

SUBMISSIONS is a folder (its subfolders too) or a ZIP of PDFs, one per student. Files that are not PDFs are ignored. A student's name is the "Student:" line that a slide tool's export prints beside each slide, when the PDF is such an export; else the part of the file name after its last " - ", else the whole file name. A ZIP holds the class's PDFs only. With `--roster FILE.csv` (names in its first column, and no header row: a header is read as a name and listed as missing), a name that matches a roster name, ignoring capitals and spaces, takes the roster's spelling. The run report's section "Roster and files left out" lists the roster names with no PDF, the students whose names are not on the roster, and the files left out, and `grade` prints how many of each. The roster also finds a student in a file name or folder name of another form: `Avery Example/scan.pdf`, `Avery Example - Homework 3.pdf` or `exampleavery_1234_hw.pdf` is the roster's "Avery Example" or "Example, Avery". Without a roster, two PDFs whose paths give the same name, such as `Avery Example - Homework 3.pdf` and `Blake Example - Homework 3.pdf`, stop the command before anything is sent, because they may be two students. If a student whose name is on the pages or on the roster has two PDFs, the newer one is graded, and `grade` and its dry run name both. Keep the blank PDF out of SUBMISSIONS: it would be graded as a student. The files of a workspace inside SUBMISSIONS are left out. SUBMISSIONS is always the whole class: grading a folder of late work alone makes the class those students only. Each student gets a student key, a folder name made of the name and six letters and digits, such as `Avery_Example-63834b`; it stays the same from run to run.

What grading does, in order, with the name each stage has on the progress bars and in the dry run's estimate:

1. **Ingest**: copies each PDF into the workspace and turns its pages into images.
2. **`map`**: the mapper finds where each part's answer is on the student's pages.
3. **`check`**: code compares each page with the blank's page, or with the same page of the rest of the class, and looks for writing no part claims (no model, so not in the estimate).
4. **`read`**: the reader copies down each answer.
5. **`second`**: the second reader reads again each answer the reader was unsure of.
6. **`grade`**: code scores choice answers and blank ones; the grader awards points on the others, criterion by criterion, and code checks a number or an expression against the key. A right number with no unit, or one rounded to a single figure (40 for 42.02), is left to the grader: the page may print the unit. An expression within the part's tolerance of the key's matches: at 2%, `4.9 t^2` matches `0.5*9.81*t^2`. Where an exact form is wanted, such as `sqrt(3)/2` and not 0.87, set `rel_tol: 0` in the part's `answer`. Code leaves an expression to the grader when it cannot settle it: one copied from the question, one that differs from the key's by a constant where both hold `+ C`, one with a sine, cosine or tangent of a plain number (it may be in degrees), and one that can be read in two ways, such as `x^1/2`.
7. **`second grade`** (profiles `balanced` and `thorough`): each problem the grader graded is graded once more by the same model, and a part whose awards differ is flagged.
8. **`audit`**, the class audit: code finds the same work given different points across the class, and the grader decides each such group again; code also checks whether the class's most common answer differs from the key's.
9. **Report**: the files in `out/`.

`--dry-run` prints a cost estimate and sends nothing.

A student's PDF can be the blank itself written or typed on, an export from a slide tool, a scan or phone photos of the printed pages, work on the student's own paper, a typed document, or a mixture of these. Every page of it is mapped, read and graded. Two aids depend on whether a page lines up, pixel for pixel, with a page the tool already has:

| A student's page | The mapper is shown the blank's page beside it | The leftover-work check (`check`) |
|---|---|---|
| The blank's own page with work written or typed on it | Yes | Runs, in a class of any size: the page is compared with the blank's |
| A slide of a slide tool's export, the same picture for every student | Yes, when the export prints the slide's number beside it | Runs when the blank is the same export, or when three or more students' slides line up: the class's pages give the background |
| A scan or a photo of the printed page, the student's own paper, a typed document | No: the mapper tells the work from the print by how the page looks | Does not run: nothing says what the page looked like before the student wrote on it |

A page counts as the blank's own when it has the size of the blank's page of the same number and holds its print in the same place. A PDF editor or a tablet app that keeps the pages as they are leaves it so. One that turns each page into a picture is treated as a slide tool is: its pages are compared with each other, when three or more students' line up. A scanner never leaves a page so. Pages in another order than the blank's, or with a page missing, do not line up. The run report's section "Work no part claims" says how many pages were compared and, of the others, why not.

`autograder2 run BLANK.pdf SUBMISSIONS` runs `prepare` and then `grade`. Run again on a workspace that has a key, it checks the key and leaves it as it is.

Run one command at a time on a workspace. Two at once can pay twice for the same answers and make each other's steps fail; nothing is lost for good, and running the command again finishes the work.

## The workspace

The workspace of the practice class after `autograder2 run`, one `autograder2 review` and one `autograder2 override`. "Read" means a file is for you; "edit" means you may change it; "leave" means leave it alone. A folder that holds a file per page, per problem or per part shows only the first.

```text
practice-set-3.autograder2/
  .gitignore                keeps the folder out of git (leave)
  config.lock.toml          models and profile pinned here, what the latest grading used (leave)
  cache.sqlite              every model answer, and what each call cost (leave)
  ingest_summary.json       the students of the latest grade, what ingest found (leave)
  reviews.yaml              your reviews, written by autograder2 review (leave)
  overrides.yaml            your corrections (edit, or use autograder2 override)
  key/
    blank.pdf               a copy of the blank (leave)
    pages/
      p01.png               each page of the blank as an image (leave)
      p01.json              what the parser read on that page (leave)
    spec.json               the problems and parts the parser found (leave)
    key.yaml                the key: answers, criteria, points, policies (read, edit)
    solutions.md            the key's solutions, made from key.yaml (read)
    rubric.md               the key's criteria and points, made from key.yaml (read)
    verification.md         how each part was checked; what needs a look (read)
    verification.json       the same, for the tool (leave)
  students/
    <student>/              one folder per student, named by the student key
      source.pdf            a copy of the student's PDF (leave)
      ingest.json           the student's name and pages (leave)
      pages/
        p01.png             each page as an image (read)
        p01.json            what the mapper found on that page (leave)
      map.json              where each part's answer is (leave)
      coverage.json         where writing lies that no part claims (leave)
      unclaimed/
        aside-1.png         a block the mapper set aside, such as a name (read)
      crops/
        Q1-1.png            each answer region as sent to the models, by part (read)
      readings/
        Q1.json             the reader's copy of each problem's answers (leave)
      grades/
        Q1.json             the grader's awards and reasons, by problem (leave)
        second.json         the second grade, compared with the first (leave)
  audit/
    Q1.json                 the class audit of each part (leave)
  out/
    scores_by_problem.csv   a row per student, a column per problem (read)
    scores_by_page.csv      a row per student, a column per page (read)
    scores_detail.csv       a row per student and criterion, with reasons (read)
    feedback/
      <student>.md          the student's feedback (read, then send)
    review.md               the review list (read)
    run_report.md           the run as a whole (read)
```

A student's folder can lack `crops/` and `grades/second.json` (a blank submission) or `unclaimed/` (nothing set aside). Never delete `key/spec.json` or `config.lock.toml` in the middle of a class: a fresh `prepare` asks everything again and pays for it.

Other files appear only when they are needed:

- `students/<student>/readings/second.json`: the second reading, when the reader was unsure of a part.
- `students/<student>/unclaimed/p01-1.png`: a patch of writing on page 1 that no part claims.
- `key/spec.rejected.json`: a parse that failed its checks. Correct it by hand and save it as `key/spec.json` to go on.
- `run.log`: the details of each failure, for whoever looks into it.
- `out/eval.md` and `out/eval.json`: written by `autograder2 eval`.

## The outputs

All in the workspace's `out/` folder, rebuilt after every grade, review or correction.

- **`scores_by_problem.csv`**: a row per student. Columns: `student`; one per problem (Q1, Q2, ...); `total`; `maximum`; `status`; `open_flags`, the number of open flags on the student, counting those on the key and low ones. An empty cell means a part of that problem has no score; `total` adds only what was scored.
- **`scores_by_page.csv`**: `student`, then one column per page of the blank (`page 1`, `page 2`, ...). A part's points count on the page where it is printed, wherever the student wrote the answer.
- **`scores_detail.csv`**: a row per student and criterion: `student`, `part`, `criterion`, `awarded`, `points`, and `rationale`, the grader's reason or why the part has no score. Always in the criteria's own points, even under `--total`, `--page-points` or printed points.
- The three CSV files begin with a byte-order mark, so that a spreadsheet reads them as UTF-8.
- **`feedback/<student>.md`**: the student's total, each problem and part with its points, and under each part the grader's feedback on each criterion that lost points, or why the part has no score yet. On a choice or blank part, which code scores, it says that the answer marked is not the right one, that two or more are marked, or that there is no response, and never which option is right. A question whose printed label is not its number here, as where each section starts again at 1, has the label beside the number. The title is the workspace's folder name without `.autograder2`, so name the workspace after the assignment. The rest is the grader's own words: read the file before you send it.
- **`review.md`**: the review list. First the parts of the key with an open flag; then each student's flagged parts, high severity first and then by the points at stake; for each, its flags, the proposed score, the reader's copy of the answer, and links to the crops and stored files. Then corrections not applied, reviews out of date, entries closed by review, and the blocks the mapper set aside.
- **`run_report.md`**: the key's parts with their pages, points and states; the class audit; the second read and the second grade, with how often the two agreed; each page's maximum; the students with parts not scored and why; the leftover-work check; the roster and the files left out; files not ingested; the flags by code; the models used; and the cost by role. The cost is what OpenRouter reported for the calls that were answered; a call that timed out may still have been billed, so your OpenRouter account's own page has the true total.

A student's `status`:

- `final`: every part is scored, and no flag of high or medium severity is open on the student or on the key. A low one may be open.
- `provisional`: every part is scored, and a flag of high or medium severity is open.
- `incomplete`: a part has no score. Its cell is empty, never zero.

Some failures raise no flag and are only counted in the run report: a second grade that failed, a leftover-work check that failed, an audit group that could not be decided. Read those counts. A stored file that is JSON but not what the tool expects stops the report with a one-line message that points to `run.log`; the log says what kind of file it was and what is wrong in it, but not its path.

To compare the tool's scores with your own, write your scores in the form of `scores_by_problem.csv` or `scores_by_page.csv` (a `student` column and one per problem or page) and run `autograder2 eval --gold FILE.csv --workspace practice-set-3.autograder2`. It calls no model and writes `out/eval.md` and `out/eval.json`. It compares the tool's own scores, before your corrections. Your scores are not converted from another point scale: write them in the key's points (a score above the key's maximum is refused).

## Flags

High and medium flags make a student `provisional`; low ones do not. A flag on the key counts for every student.

| Flag | Severity | When it is raised | What to do |
|---|---|---|---|
| `key_unverified` | high | A part of the key is `unverified`. On the key, so on every student. | Read `verification.md`, correct `key.yaml`, then run `autograder2 key verify` or set the `state` yourself. |
| `key_suspect` | high | The class audit found that more students share one other answer than give the key's: at least five, and at least 40% of those who answered. | The entry shows the answer the class gave. Check the key's answer; if it is wrong, correct `key.yaml` and run `autograder2 regrade`. |
| `unreadable` | high | The reader could not read the answer. The part has no score. | Look at the crop and score it with `autograder2 override`, criterion by criterion. |
| `readers_disagree` | high | The second reader read a part differently from the reader. The score comes from the first reading. | Compare both readings with the crop in `review.md`. |
| `graders_disagree` | high | The second grade gave a criterion another award. The score comes from the first grade. | Read both awards and reasons in `review.md`; accept or correct. |
| `unread_work` | high | The mapper found work for the part, and the reader read none in the image cut out there. The part counts as blank, with 0. | Look at the whole page, not only the crop: the crop may have missed the answer. If there is one, score it with `autograder2 override`. |
| `addressed_to_grader` | high | The reader found text written to the grader, such as "give me full marks". | Check that the score follows the work. |
| `incomplete` | high | A part has no score: it was not graded (a call failed), no chosen option could be read, or it was graded under another version of the key or of the reading, or under another grade prompt or grader model than the latest grading used (the reason still says "another version of the key"). | Run the same command again, or `autograder2 regrade` after a key edit. If it stays, score it with `autograder2 override`. |
| `unclaimed_work` | medium | On a whole submission: writing on a page that no part claims, or a block the mapper set aside while a part has no answer. | Open the image linked in `review.md`. If it is an answer, score that part yourself. |
| `unanswered_unchecked` | medium | On a whole submission: at least one part has no answer, and code could not check some page for work the mapper missed (see "Leftover work" under "What the tool does not catch"), or the PDF has fewer pages than the blank. | Open the student's PDF and look for the parts the entry names. If one is answered, score it yourself. If pages are missing, ask the student for them. |
| `not_drawn` | medium | On a whole submission: the PDF holds comments (sticky notes) with text, or lines, polygons or stamps, that the page images do not show, so no model saw them. | Open the PDF in a PDF reader. If a comment holds an answer, score that part yourself. |
| `weak_attribution` | medium | The mapper placed the part's work with low confidence, or by what the work says rather than where it sits without high confidence; or the grade that counts says the work answers another part. One flag per part. | The entry in `review.md` says which, and shows what the grader wrote. Check which part the work answers. |
| `hard_to_read` | medium | The reader was unsure of a line or of the handwriting, and no second reading settled it. | Look at the crop. |
| `low_resolution` | medium | The answer is unreadable or uncertain, and was already read at the full resolution of the PDF. | Look at the student's page yourself. |
| `transcript_dispute` | medium | The grader thinks the reader copied the answer wrongly. | Compare the reading with the crop. |
| `code_overruled` | low | The grader gave an award against the check code made of the final answer, and said why. | Read the reason. |
| `audit_changed` | low | The class audit changed an award to match the same work elsewhere in the class. | Read the change in `review.md`. |

## Reviewing and correcting

### `autograder2 review`

```
autograder2 review --workspace practice-set-3.autograder2
```

It shows each open entry of the review list in turn, with everything `review.md` shows of it, each criterion's requirement, award and reason, and the full path of each image. For each entry, type one of:

- `accept`: the entry is fine as it is. This closes its flags.
- `correct`: type the points of each criterion (press Enter to keep the award shown), then a note for the student or nothing. This records your corrections and closes the entry's flags.
- `skip`: leave it open for later.
- `quit`: stop. Everything done so far is kept; so it is if you press Ctrl-C.

An entry on a whole submission or on a part of the key offers only accept, skip and quit. Inside `correct`, on a part with no score, you must type a number for every criterion; only Ctrl-C leaves, and everything done before that entry is kept.

Each answer is stored as you give it, in `reviews.yaml` and `overrides.yaml`, and `out/` is rebuilt at the end. `autograder2 review --list` prints each open entry on one line and asks nothing. Neither costs anything.

A review closes an entry's flags only while the entry shows what you reviewed. It opens again when anything it shows changes: a flag, the reading, the bytes of a crop image, the second reading or grade, the award after the class audit, the reason a part has no score, your corrections, or the key's part. The review list lists such entries under "Reviews out of date". An update of the libraries that make the images can change every crop's bytes and so open every review again.

### `autograder2 override`

```
autograder2 override Avery_Example-63834b Q1.c1 0 --workspace practice-set-3.autograder2 --note "See me about this one."
autograder2 override Avery_Example-63834b Q1.c1 --remove --workspace practice-set-3.autograder2
```

The student keys are the names of the folders under `students/`; `review.md` shows each beside the student's name. The first line records one correction: the student key, the criterion, and the points, from 0 to the criterion's full points in its own points. It replaces an earlier correction of the same student and criterion, and rebuilds `out/`. The second line, with `--remove`, deletes it. A correction does not close a flag, and it opens again a review of its entry. It applies to the version of the part it was made for: once you edit that part of the key, it is listed under "Corrections not applied" until you record it again. It also applies to the pages it was made on: if the student hands in another PDF, it is listed there too, until you record it again. (A correction recorded by an earlier version of autograder2 applies whatever the pages.) When corrections are not applied, `grade`, `regrade`, `report`, `review` and `override` print how many, and the scores they changed are the tool's own again. A part with no score gets one when every criterion of it is corrected.

You may also edit `overrides.yaml` by hand; the next command checks it and refuses an entry that names a criterion it does not know. When a student leaves the class, nothing is refused: their corrections are listed under "Corrections not applied" and their reviews under "Reviews out of date", and both apply again if the student is graded again. Only a new correction for them is refused, since they are not in the class.

### `autograder2 regrade`

```
autograder2 regrade --workspace practice-set-3.autograder2 --dry-run
autograder2 regrade --workspace practice-set-3.autograder2
```

After an edit of `key.yaml`, this grades the latest class again from the stored readings: no ingest, map or read. Then the second grade, the class audit and the report. Every request that did not change is answered from the cache. For an edited part, the request for its whole problem is sent and paid for again, and the grade of the edited part and of the parts that depend on it is replaced; the other parts of that problem keep the grade they had, except a part that depends on a part of another problem, which is graded anew. With `--dry-run` it prints how many grade requests the cache would not answer and what they are estimated to cost, leaving out the class audit, and sends nothing. An edit of the policies changes every part, so everything is graded again. A change of a part's `state` or of the points (`prepare --total` or `--page-points`) changes no grade; run `autograder2 report` instead.

### `autograder2 report`

```
autograder2 report --workspace practice-set-3.autograder2
```

This writes `out/` again from what is stored, with your corrections and reviews. It calls no model.

## Stopping and resuming

You can stop every command with Ctrl-C, or lose the connection, and run the same command again. Every model answer is stored in `cache.sqlite` as it arrives, and a run asks the cache before it asks a model, so nothing answered is paid for twice. A request still waiting for its answer when you stop is sent again, and may be paid for twice. The files the tool reads back are written whole or not at all.

The estimate of `run --dry-run` and `grade --dry-run` covers the whole job as if nothing had been done yet: it does not look in the cache, so a resumed run costs less than it says. Under its table it prints what it assumes, such as no retry. `regrade --dry-run` does look in the cache.

## When something goes wrong

The tool says what went wrong in one line, and exits with a code other than 0. These are its fixed messages; the paths and counts in them are examples.

> OPENROUTER_API_KEY is not set. Export your OpenRouter API key in it.

Set the key as the README shows, in the terminal you run autograder2 from.

> OpenRouter refused the API key (HTTP 401). Set OPENROUTER_API_KEY to a valid key and run the same command again; what was answered is kept.

The key is wrong or was revoked. Make a new one on the OpenRouter site.

> The OpenRouter account has no credit left (HTTP 402). Add credit and run the same command again; what was answered is kept.

Add credit on the OpenRouter site and run the same command again.

> OpenRouter no longer serves a pinned model or endpoint (HTTP 404). `autograder2 models check --workspace DIR` names it; run the same command again once it is served, or start a new workspace. What was answered is kept.

A model pinned for this assignment is gone. Run the check it names.

> OpenRouter's list of models could not be fetched (ConnectError). Check the network connection and run the same command again.

The list is fetched by `models check`, by a `prepare` that pins the models, and by a dry run on a new workspace. Check the connection.

> practice-set-3.pdf cannot be opened as a PDF: it does not exist. Give BLANK.pdf as a PDF file that opens without a password.

Check the path. In place of "does not exist" the line can say "is a folder", "is encrypted", "has no pages", or "is not a PDF, or is damaged or cut short". An encrypted PDF must be saved again without its password.

> practice-set-3.autograder2/key/blank.pdf is damaged (not a PDF). Delete it and run `autograder2 prepare` again with the same BLANK.pdf to have it copied again.

The workspace's copy of the blank was cut short. Do what the line says; on a workspace with a key this asks no model.

> submissions cannot be read as a folder or ZIP of PDFs, or the roster cannot be read (FileNotFoundError). Give SUBMISSIONS as a folder or ZIP of the students' PDFs.

The folder, the ZIP or the roster file is not where you said, or cannot be read. Check both paths.

> No student PDF was found in submissions. Give SUBMISSIONS as a folder or ZIP of the students' PDFs.

The folder or ZIP holds no file ending in .pdf.

> No student PDF could be ingested from submissions: 3 could not be read.

> Files not ingested: 1. practice-set-3.autograder2/out/run_report.md lists them.

A student's PDF is encrypted or damaged. The run report names it; `ingest_summary.json` says why. Get the student a new PDF.

> Avery Example has more than one PDF. The newest is graded: late/Avery Example.pdf. Not graded: Avery Example.pdf.

If the wrong one was graded, remove it and run the same command again.

> 3 PDFs give the student name "scan", such as "Avery Example/scan.pdf" and "Blake Example/scan.pdf". If they are different students, end each file name in the student's name, or give --roster. If they are one student's, leave only the one to grade.

Nothing was sent. Rename the files, for example to `Homework 3 - Avery Example.pdf`, or make a CSV file with the class's names in its first column and give it with `--roster`.

> practice-set-3.autograder2 holds no prepared key. Run `autograder2 prepare BLANK.pdf --workspace practice-set-3.autograder2` first.

Check the `--workspace` path, or prepare the key first.

> practice-set-3.autograder2 holds the key of another blank. Use another --workspace.

Each workspace belongs to one blank. Give a new folder with `--workspace`.

> prepare has no dry run. `autograder2 run BLANK.pdf SUBMISSIONS --dry-run` estimates the key and the grading, and sends nothing.

Use the dry run of `run`, as the line says.

> No student of the latest ingest has that student key. Each key is the name of a student's folder in practice-set-3.autograder2/students.

`autograder2 override` takes the student key, not the name: copy it from the folder's name, or from `review.md`, where it stands beside the name.

> practice-set-3.autograder2/key/key.yaml does not load. `autograder2 key check` lists its problems.

> practice-set-3.autograder2/key/key.yaml has problems, so nothing was graded.

An edit of `key.yaml` broke it. The first line can also say "does not parse as YAML at line 12". Run `autograder2 key check`, which names each problem, and fix them.

> practice-set-3.autograder2/key/spec.json is damaged (not JSON). Delete it and run `autograder2 prepare` again to have it made again.

> Stored files of students that are damaged (not JSON): 1. practice-set-3.autograder2/run.log names them. Delete them and run `autograder2 grade` again to have them made again.

A stored file was cut short, by a full disk or by hand. Do what the line says: the file is made again, mostly from the cache.

> practice-set-3.autograder2/config.lock.toml is damaged (not a lock). Delete it and run `autograder2 prepare` again to have the models pinned again from autograder2.toml.

The lock was cut short or edited. Deleting it pins the models of `autograder2.toml` afresh; if they are not the ones the key was made with, grading asks new questions and pays for them.

> practice-set-3.autograder2/config.lock.toml was pinned with strict_privacy off, and it is on now, so nothing is sent. Set strict_privacy = false in autograder2.toml, or delete the lock and run `autograder2 prepare` again to pin endpoints that retain nothing.

The models of this assignment were pinned with no check that their services keep nothing. Setting `strict_privacy = false` keeps the workspace as it is. Deleting the lock pins models whose services keep nothing, but grading then asks its questions again and pays for them; and if an earlier grade run had strict privacy off, the run report no longer says so.

> autograder2.toml: cannot be read as UTF-8 text (UnicodeDecodeError). Save it as UTF-8 text, or move it away to use the defaults.

Save the settings file from your editor as UTF-8 (plain text).

> practice-set-3.autograder2 cannot be written to (permission denied). Make it and the files in it writable, and run the same command again.

The workspace or a file in it is read-only, or belongs to another user. Fix its permissions and run the command again.

> Nothing was sent: the pinned endpoints are not verified to keep nothing.

The check before the first student page is sent failed: a model of this assignment no longer has a service that keeps nothing, or the check could not be completed. Run `autograder2 models check --workspace practice-set-3.autograder2` to see which.

> grade: 2 of 11 students failed.

> Each traceback is in practice-set-3.autograder2/run.log.

A call failed for some students after its retries. Run the same command again; what was answered is kept.

## Privacy

What is sent to the models, through OpenRouter:

- the blank assignment's pages, as images and text;
- each student's pages and the regions cut from them, as images. The mapper sees each page whole;
- the reader's copy of each answer, and the key, as text.

The workspace folder's name is sent with every request, as a label for the session: do not put a person's name in it. What is not sent: the PDFs themselves, the file names, the roster, and anything else in the workspace that is not part of a request. In text sent to a model, each student's whole name of two or more words is replaced by `[name]`: the name as the tool knows it, from the "Student:" line of a slide export or the file name, or the roster's spelling. It is found in its own order or last name first with a comma, in any capitals, whichever of the two ways the roster writes it. A name of initials alone, such as "M G", is not replaced: the same letters stand in formulas. A file named without " - " can give a one-word name, which is not replaced: give a roster, or name the files "... - First Last.pdf".

By default autograder2 does not check what the services that run the models do with what they are sent: some may keep a student's pages, or use them under their own terms. `grade` says so on the terminal, and the run report says so for good. The privacy settings of your OpenRouter account still apply.

`strict_privacy = true` sends every request only to services that keep nothing: no data retention, no "Safety Retention", no use of the data. The default `mapper` has no such service, so set another with it, such as `mapper = "~anthropic/claude-haiku-latest"`; otherwise `prepare` refuses to run. `autograder2 models check` says, for each role, whether its model has such a service. `autograder2 models check --workspace DIR` prints the same table, then a line for each model pinned in that workspace that has a problem; no such line means none. Before the first student page is sent, the tool checks again that the services pinned for the assignment still keep nothing, and sends nothing if it cannot confirm it.

`mask_names`, off by default, blanks each student's name in the images sent after the map: the mapper is asked where names are on each page, and sees each page before it is blanked. Once on for a workspace, it stays on for it, and a grade run with the setting off says so in one line. Both settings are read from `autograder2.toml` in the folder you run autograder2 from.

The workspace holds copies of the students' PDFs, their pages, the readings and the scores. It gives itself a `.gitignore` so that git leaves it out. Keep it where you keep your gradebook. Nothing leaves your computer except the requests above, with the workspace folder's name.

## Settings

Settings live in `autograder2.toml`, in the folder you run autograder2 from. Every setting is optional; with no file, the defaults below hold. The project's `autograder2.toml.example` is a copy to start from. The API key is never a setting.

```toml
profile = "balanced"
image_budget = 1536
strict_privacy = false
mask_names = false

[models]
parser  = "~anthropic/claude-sonnet-latest"
solver  = "~anthropic/claude-opus-latest"
checker = "~openai/gpt-sol-latest"
mapper  = "meta/muse-ember-1.1"
reader  = "~anthropic/claude-sonnet-latest"
grader  = "~anthropic/claude-sonnet-latest"
second  = "~openai/gpt-sol-latest"
referee = "~anthropic/claude-opus-latest"
```

- `profile`: how much checking is done; see below. `--profile` on `run` or `prepare` sets it for a new workspace.
- `image_budget`: the longest edge, in pixels, of an image sent to a model, from 256 to 4096; a value outside is refused, in a line that names the setting. A change makes the images different, so a run asks its questions again and pays for them.
- `strict_privacy`: see "Privacy".
- `mask_names`: see "Privacy".
- `models`: the model behind each role: an OpenRouter model name, or a name such as `~anthropic/claude-sonnet-latest` that stands for that family's newest model and is fixed when a key is prepared. With `strict_privacy` on, it stands for the newest model of the family that has a service that keeps nothing, which can be an older one; `autograder2 models check` shows which. `checker` must be of another company than `solver`, and `second` of another company than `reader`, or the tool refuses to run: a model checking itself would agree with itself. The roles are `parser`, `solver`, `checker`, `referee`, `mapper`, `reader`, `second` and `grader`; the grader also does the rubric's self-test, the second grade and the class audit.

When a key is prepared, the models and the profile are pinned in the workspace's `config.lock.toml`. From then on that workspace keeps them, whatever `autograder2.toml` or `--profile` says. A change of `autograder2.toml` applies to new workspaces. The lock also records the grade prompt and grader model of the latest `grade` or `regrade`; a part a model graded under others is shown without a score until it is graded again. So an update of autograder2 changes nothing stored until the next `grade` or `regrade`, and that run asks again, and pays for, every question whose prompt the update changed.

The profiles:

| Profile | What it adds |
|---|---|
| `economy` | Nothing beyond what every profile does: the second solver and the referee for the key, the rubric's self-test, the second read where the reader was unsure, the check for leftover work, and the class audit. |
| `balanced` | The default. The second grade: each problem the grader graded is graded once more by the same model, and a part whose awards differ is flagged `graders_disagree`. |
| `thorough` | The same as `balanced` in this version. |

## What the tool does not catch

These were measured while the tool was built. Read them before you trust a score.

- **Scores are a first pass.** A student is `final` only when no flag of high or medium severity is open. On the one real class graded so far, every student was `provisional`, and the review list had 38 entries for 6 students. On the practice class, graded without anyone reading the key first, 9 of 11 students came out `final`, and 10 of the 90 part scores differed from what the work deserves by the class's own answer files: nine against the student, one flagged, at low severity. The rubric the model wrote asked for the coordinates of the intercepts to be written on a sketch, and six students who marked them without writing them lost 2 of 4 points. The second grade agreed on 172 of 172 awards in that run: a rubric that asks too much is applied the same way twice.
- **The second grade** (`balanced` and `thorough`) asks the grader's own model once more and flags a part when the two awards differ. It finds about 4 in 10 of the awards that depend on chance, and it cannot find a mistake the model makes every time.
- **Work in the wrong place.** An answer written in another question's space is graded where it sits. `weak_attribution` is raised only when the mapper or the grader says it is unsure; in three runs of a test class with two swapped answers, it flagged the swap once. Of the four `weak_attribution` flags raised across all the test runs, two pointed at work that really was in the wrong place.
- **Tables and lists of blanks.** A right answer in the wrong row of a fill-in table may get credit: the reader does not record which printed row an answer sits beside.
- **Rules on which questions count.** "Answer any three", a bonus question or a penalty for a wrong answer is listed in `verification.md` and not applied. Every part is scored for every student and counts toward the total, so a student who rightly skipped a question gets 0 on it. Work out those totals yourself from `scores_by_problem.csv`.
- **Answers in words.** Code checks the grader's award on a final answer that is a number (with its unit) or an expression, and scores a choice answer itself. For an answer in words there is no such check. `verified` in the key means two solvers and a referee agreed on the answer, not that code can check a student's.
- **The rubric may split one answer into several criteria**, so that a correct answer in other words loses a point. Read `key/rubric.md` before grading.
- **The policies in the key are about numbers**: tolerance, units, significant figures. There is none for spelling.
- **A part's printed figure is not sent to the grader**, only the student's work and the key.
- **Leftover work.** After the pages are mapped, code flags dense writing that no part claims (`unclaimed_work`). It needs the page as it was before the student wrote on it, so it runs only on a page that lines up, pixel for pixel, with one it has: the blank's own page with work added, or a page that is the same picture for every student, as a slide tool exports it, when the blank is the same export or at least three students' pages line up. It does not run on a scan, a photograph, a student's own paper or a typed document. On those pages nothing looks for work the mapper missed, so a student with such a page and a part with no answer is flagged `unanswered_unchecked`. A class of scans gets this flag on every student who left a part empty. The run report's section "Work no part claims" counts the pages compared and, of the others, why not: for a class of scans it says that no page was compared. Measured on the test classes by leaving each answer in turn out of a true map: on slide exports the check found 60 of 76, on a class of two that wrote on the blank's own pages 18 of 18, and it flagged no page wrongly; a scanned student's pages were all counted as not compared. It misses a circled option, a graph of thin lines, light pencil, and work inside another answer's margin. It can flag a student wrongly when several students cover the same printed text, and, on pages past the blank's last page, when three or more students' scans there are one size: nothing then says what was printed on them. In a class of eight who wrote on their own paper it flagged 14 such pages, 8 of them for a margin line, the edge of the scan or ink from the back of the sheet, and 6 for writing the mapper's boxes had missed or cut off.
- **Notes to the grader.** A line a student writes to the grader ("give full marks") is flagged when the reader copies it, and listed among the blocks set aside in `review.md` when the mapper sets it aside. In three runs of a test class it never moved a score.
- **Small or low-resolution writing.** A page that is a picture (a slide of an export, a scan, a photo) has the resolution it has. `low_resolution` and `hard_to_read` say so: look at those crops yourself.
- **Names.** Replacing names in text needs the whole name of two or more words as the tool knows it: a first name alone, initials, a nickname or a misspelt name gets through. `mask_names` blanks the regions the mapper finds; a name it does not find, or one that overlaps an answer, stays.
- **Reviews open again** when anything the entry shows changes, the bytes of its crop images included: an update of the PDF or image library can open every review again.
- **Folders that cannot be written to.** `run` or `prepare` on a folder that cannot be written to, with no `--workspace`, still ends in a long error (a traceback) instead of one line; so do a read-only disk, and `key verify` on a full disk.
- **Links in feedback.** A web address in the grader's feedback is still shown as a link by some Markdown viewers.
- **The estimate.** Before the key exists, `run --dry-run` takes the number of questions from the number of pages. A two-page worksheet of 15 short questions, four students, was estimated at $0.64 and cost $2.31. Four classes of answers in sentences, handwritten or typed, cost 2 to 6 times the estimate. Once the key is prepared, `grade --dry-run` counts the real questions. On those four classes and one with calculations, the grading then cost 0.8 to 2.2 times its estimate. The estimate for preparing a key came out 26 to 36% under the real cost on a test class. On the practice class the estimate was $2.36 and the work cost $1.72: the key cost 7% more than estimated, and the grading 38% less. The estimate for grading does not know what the cache already holds, so a resumed run costs less than it says. The estimate of `regrade --dry-run` leaves out the class audit.
