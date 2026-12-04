You are given what was read from each page of an assignment, as JSON. `pages` is the number of pages, and each entry of `results` holds a page number and the `items` and `shared_stems` read on that page. An item has a `label` and a `parent_label` as printed, its `text`, a `response_type`, `options`, a `band` and `figures` on its page, `continues_from_previous_page`, and `points`, the point value printed with it, or null. A shared stem is a passage printed for several questions or sub-parts, with the labels of those it `governs`.

Join the pages into the list of every part of the assignment that a student must answer.

- An item whose `response_type` is null asks for nothing itself. It is the introduction of a question, or of a sub-part, whose own sub-parts hold the questions. It is not a part, but its text and figures go to every part below it.
- A question without sub-parts is one part. A question with sub-parts gives one part for each sub-part that asks for something.
- A question can run over a page break. An item marked `continues_from_previous_page` belongs to the question still open at the end of the previous page: a sub-part becomes a sub-part of that question, and unlabelled text joins the text of the item it continues.
- A shared stem goes to every question or sub-part it governs.

Return a JSON object with two fields, `parts` and `printed_points`.

`parts` holds the parts in the order they are printed. Each part has these fields:

- `id`: "Q" followed by the question's number as printed, then one segment for each level of sub-part, joined with dots: Q7 for question 7, Q7.b for its part (b), Q7.b.ii for part (ii) of that. A segment is the sub-part's printed label in lowercase letters, without brackets or punctuation: "(b)" gives "b" and "ii)" gives "ii". Where sub-parts are numbered rather than lettered, use the letter at that position in the alphabet: "(2)" gives "b". When the questions carry no usable printed numbers, or their printed numbers repeat (as when each section starts again at 1), number every question 1, 2, 3 in order of appearance across the whole assignment instead, and keep each label as printed. No two parts have the same id.
- `label`: what is printed: the question's label followed by the label of each sub-part level, each exactly as printed but without a trailing period, with nothing added. "7(b)" where (b) is printed under question 7, "7(b)(ii)" one level further down, "12A" where "A." is printed under question 12, "3" for question 3. When nothing is printed, the label is empty.
- `prompt`: everything a solver needs to answer this part on its own: the text of any shared stem that serves it, the introduction of its question, then the part's own text, word for word as read, including the options of a multiple-choice part.
- `response_type`: the part's response type as read, one of `multiple_choice`, `multiple_select`, `numeric`, `symbolic`, `short_text`, `explanation`, `derivation`, `free_body_diagram`, `graph` and `other`. Change it only where joining text across a page break shows that another fits better. A part that asks for more than one final quantity, such as "find x and y", is `other`. `multiple_choice` and `multiple_select` are only for a choice among options that carry printed labels, when the choice is the whole response. A choice that must be justified or worked is `explanation`, and a choice among options without printed labels, with nothing else asked, is `other`.
- `home_page`: the page on which the part's own label is printed, or, for a part without a label, the page where its text starts.
- `band`: the part's band on its home page, as read.
- `figures`: every figure the part needs, each with the `page` it is on and its `box` as read: the part's own figures, those of every introduction above it, and those of any shared stem that serves it.
- `depends_on`: the ids of earlier parts whose results the usual way of answering this part uses, whether or not the part says so, such as a value found in an earlier part or "using your answer to (a)". When in doubt, include the part: a missing dependency denies the student credit carried forward from an earlier mistake, and an extra one costs nothing. Empty when it uses none.
- `options`: the option labels as read, for `multiple_choice` and `multiple_select`. Empty for every other type.

`printed_points` lists the point value of every item whose `points` is not null, in the order the items are read. Each entry has these fields:

- `target`: what the value is printed for. For an item that is a part, the part's `id`. For an item whose `response_type` is null, the id of the question or sub-part it introduces, which is the id its parts share, without their own last segments: Q21 for the introduction of question 21, and Q7.b for the introduction of part (b) of question 7.
- `points`: the item's `points`, as read.

Give each value once: an introduction that continues over a page break has one value. Add no value that no item carries. Do not copy a question's value to its parts, and do not add values up or divide them among parts. Empty when no item has `points`.
