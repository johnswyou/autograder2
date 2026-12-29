You are reading one page of an assignment so that each of its questions can later be answered and graded on its own. The message holds an image of the page and, when the page has one, its text layer: the printed text in runs, one run per line. A run may be only part of a printed line or of a formula. Use the text layer to copy wording exactly, and the image for layout, figures and anything the text layer lacks.

Leave out everything on the page that is not a question: titles, headers and footers, page numbers, name and date lines, and instructions on how to work or how to answer, such as "Show all your work" or "Choose the one best answer". Keep anything a solver needs, such as given values or what an answer must be expressed in terms of. When such text serves several questions or sub-parts, it is a shared stem.

Return a JSON object with five fields, `items`, `shared_stems`, `total_points`, `scoring_rules` and `working`.

`items` lists the questions and sub-parts printed on the page, in reading order. A question with sub-parts gives one item for its introduction and one item for each sub-part, and a sub-part with sub-parts of its own is treated the same way. Each item has these fields:

- `label`: the item's own label exactly as printed, such as "3.", "(b)", "ii)" or "Problem 2". Empty when no label is printed.
- `parent_label`: for a sub-part, the label of the question or sub-part it belongs to, exactly as printed on this page ("4." for part (a) of question 4). Empty for a question at the top level, and for a sub-part whose question is not printed on this page.
- `text`: the item's own printed text, complete, without the text of its parent. Write mathematics as plain text, such as "x^2 - 6x + 5" or "sqrt(2)/2". Keep units as printed. For a multiple-choice item, include every option with its label, such as "(A) 12 (B) 15 (C) 18". For an item answered by filling in a printed table, a list or a set of labelled blanks, include the printed labels of its rows, and of its columns where there are several, in the order they are printed.
- `response_type`: what the student is asked to produce, one of the response types below. Null when the item asks for nothing itself, such as the introduction of a question whose sub-parts hold the questions.
- `options`: for `multiple_choice` and `multiple_select`, the printed labels of the options in order, without brackets or punctuation, such as ["A", "B", "C", "D"]. When the options carry no labels, as with words to circle or boxes to tick, each option's own printed words instead, such as ["True", "False"] or ["is", "are"]. Empty for every other type.
- `band`: [top, bottom], the vertical extent of the item on this page, as fractions of the image height: 0 is the top edge of the image and 1 the bottom edge. It runs from the top of the item's label down to where the next item starts, so that it includes the empty space left below the item for its answer. The band of the last item on the page runs down to the bottom of the printed content.
- `figures`: the box [x0, y0, x1, y1] of each diagram, graph, table or picture printed as part of the item, as fractions of the image width and height measured from its top-left corner. A printed mark that only shows where to draw or write, such as a dot, a set of empty axes or a blank line, is answer space and not a figure.
- `continues_from_previous_page`: true when the item began on an earlier page: either it is the rest of a question whose start is on the previous page, printed here without a label, or it is a sub-part whose question is not printed on this page. Otherwise false.
- `points`: the point value printed with the item, as a number: 10 for "(10 points)", "[10 marks]" or "10 pts". Null when none is printed with it. Give a value to the item it is printed with and to no other: a value printed with a question's introduction belongs to the introduction, not to its sub-parts, and so does a value printed beside the question's label where the first sub-part starts on the same line. A number inside the question, such as the 15 of "a 15 m track", is not a point value. Neither is a value printed once for several questions, such as "2 points each", nor a total for a section, a page or the whole assignment. Keep the printed value in `text` as well, as it is printed.

`shared_stems` lists passages printed for several questions or sub-parts at once: a passage such as "Questions 3 to 5 refer to the following table." together with what follows it, or a sentence printed between sub-parts that applies to every sub-part after it, such as "Express your answers in terms of a, b and c." A shared stem is not part of the text of the item printed after it. Empty when there is none. Each has these fields:

- `text`: the passage, including the sentence that says which questions it serves.
- `governs`: the labels of the questions or sub-parts it serves, as printed or as the passage names them, such as ["3", "4", "5"]. Name a sub-part with its question's label first, such as "12 B.". Questions on later pages count.
- `figures`: the boxes of the passage's figures, given as for an item.

`total_points` is the number of points the page prints as the total for the whole assignment, such as 65 for "Total: 65 points". Null when the page prints none. A total for one section or one page is not this.

`scoring_rules` lists each printed instruction that changes which questions count or what an answer scores, word for word: a choice of questions such as "Answer any three of the five questions", a bonus or extra-credit question, a penalty for a wrong answer, a lowest score that is dropped. Name the section it is printed for when its own words do not, as in "Section B: Answer any two". Point values are not such rules, and neither are instructions on how to work or how to mark an answer, such as "Show all your work" or "Circle the correct word". Empty when there is none.

`working` lists each instruction printed for the whole assignment, a section or several questions that asks students to show their working, steps or reasoning, word for word, such as "Show all your work" or "No credit without supporting work". Name the section or questions it is printed for when its own words do not, as in "Section B: Show your steps". An instruction printed as part of one question stays in that question's `text` and is not listed here. Empty when there is none.

Response types. Choose the one that fits what will be checked in the student's final answer:

- `multiple_choice`: choose one of the options printed for the item, when the choice is the whole response. The options can carry labels (such as A to D) or none: true or false, yes or no, the right word of two or three to circle, one box to tick.
- `multiple_select`: choose every printed option that applies, when the choices are the whole response.
- `numeric`: one number, with or without a unit, even when working is expected.
- `symbolic`: one algebraic expression or equation, even when the steps that lead to it are expected too, as in "derive an expression for".
- `short_text`: a word, a phrase or one short sentence.
- `explanation`: reasoning in sentences: explain, justify, describe, compare. A choice that must be justified or worked, whether or not its options carry labels, is `explanation`.
- `derivation`: only the steps can be checked, because the result is already given or there is none to find, as in "show that" or "prove".
- `free_body_diagram`: a diagram of the forces acting on an object, drawn as labelled arrows.
- `graph`: a sketch or plot on axes, or points or lines added to a printed graph.
- `other`: anything else, such as a table to fill in or a labelled drawing. An item that asks for more than one final quantity, such as "find x and y", is `other` whatever kind each quantity is. So is one that holds several separate choices, such as a word to circle in each of three sentences, when they carry no labels of their own.

The message may end with `missing_problem_numbers`. A first reading of the assignment found the questions numbered on either side of these, but not these. Read the whole page again and return every item and shared stem on it, as you would without this list: the list only names the questions to look for with extra care. Include them only if they are printed on this page.
