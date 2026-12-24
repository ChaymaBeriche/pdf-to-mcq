# Error analysis: t5-base-window__on__window

| Signal | Predictions | Share | Mean ROUGE-L with | Mean ROUGE-L without |
|---|---:|---:|---:|---:|
| answer_leak | 76 | 0.7% | 34.19 | 48.44 |
| wh_mismatch | 2,760 | 26.1% | 35.31 | 52.95 |
| no_question_mark | 8 | 0.1% | 34.52 | 48.35 |
| repeated_word | 468 | 4.4% | 41.95 | 48.63 |
| short (length ratio < 0.5) | 349 | 3.3% | 28.88 | 49.00 |
| long (length ratio > 1.5) | 1,412 | 13.4% | 34.34 | 50.50 |

All 10,558 predictions: mean ROUGE-L 48.34, length ratio mean 1.10, median 1.00.

## The 30 lowest ROUGE-L examples

### 1. 56be4db0acb8001400a502ef (ROUGE-L 0.00)

- **Answer:** Denver Broncos
- **Window:** Super Bowl 50 was an American football game to determine the champion of the National Football League (NFL) for the 2015 season. The American Football Conference (AFC) champion \<hl\> Denver Broncos \<hl\> defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California.
- **Reference:** Which NFL team won Super Bowl 50?
- **Prediction:** Who was the AFC champion in 2015?
- **Signals:** wh\_mismatch (which -\> who)
- **Category:** 

### 2. 56beace93aeaaa14008c91e0 (ROUGE-L 0.00)

- **Answer:** Levi's Stadium
- **Window:** The American Football Conference (AFC) champion Denver Broncos defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at \<hl\> Levi's Stadium \<hl\> in the San Francisco Bay Area at Santa Clara, California. As this was the 50th Super Bowl, the league emphasized the "golden anniversary" with various gold-themed initiatives, as well as temporarily suspending the tradition of naming each Super Bowl game with Roman numerals (under which the game would have been known as "Super Bowl L"), so that the logo could prominently feature the Arabic numerals 50.
- **Reference:** What venue did Super Bowl 50 take place in?
- **Prediction:** Where was the game played on February 7, 2016?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 3. 56beace93aeaaa14008c91e1 (ROUGE-L 0.00)

- **Answer:** Santa Clara
- **Window:** The American Football Conference (AFC) champion Denver Broncos defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at \<hl\> Santa Clara \<hl\> , California. As this was the 50th Super Bowl, the league emphasized the "golden anniversary" with various gold-themed initiatives, as well as temporarily suspending the tradition of naming each Super Bowl game with Roman numerals (under which the game would have been known as "Super Bowl L"), so that the logo could prominently feature the Arabic numerals 50.
- **Reference:** What city did Super Bowl 50 take place in?
- **Prediction:** Where was the Levi's Stadium located?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 4. 56bebde53aeaaa14008c9338 (ROUGE-L 0.00)

- **Answer:** San Jose
- **Window:** The game's media day, which was typically held on the Tuesday afternoon prior to the game, was moved to the Monday evening and re-branded as Super Bowl Opening Night. The event was held on February 1, 2016 at SAP Center in \<hl\> San Jose \<hl\> . Alongside the traditional media availabilities, the event featured an opening ceremony with player introductions on a replica of the Golden Gate Bridge.
- **Reference:** In what city is SAP Center located?
- **Prediction:** Where was the Super Bowl Opening Night event held?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 5. 56bec8a13aeaaa14008c9436 (ROUGE-L 0.00)

- **Answer:** Brad Nortman
- **Window:** Newton completed 4 of 4 passes for 51 yards and rushed twice for 25 yards, while Jonathan Stewart finished the drive with a 1-yard touchdown run, cutting the score to 10–7 with 11:28 left in the second quarter. Later on, Broncos receiver Jordan Norwood received \<hl\> Brad Nortman \<hl\> 's short 28-yard punt surrounded by Panthers players, but none of them attempted to make a tackle, apparently thinking Norwood had called a fair catch. Norwood had not done so, and with no resistance around him, he took off for a Super Bowl record 61-yard return before Mario Addison dragged him down on the Panthers 14-yard line.
- **Reference:** Who punted the ball for Carolina?
- **Prediction:** Whose punt did Jordan Norwood receive?
- **Signals:** wh\_mismatch (who -\> None)
- **Category:** 

### 6. 56bf10f43aeaaa14008c94fe (ROUGE-L 0.00)

- **Answer:** Santa Clara
- **Window:** The American Football Conference (AFC) champion Denver Broncos defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at \<hl\> Santa Clara \<hl\> , California. As this was the 50th Super Bowl, the league emphasized the "golden anniversary" with various gold-themed initiatives, as well as temporarily suspending the tradition of naming each Super Bowl game with Roman numerals (under which the game would have been known as "Super Bowl L"), so that the logo could prominently feature the Arabic numerals 50.
- **Reference:** What city did Super Bowl 50 take place in?
- **Prediction:** Where was the Levi's Stadium located?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 7. 56bf10f43aeaaa14008c94ff (ROUGE-L 0.00)

- **Answer:** Levi's Stadium
- **Window:** The American Football Conference (AFC) champion Denver Broncos defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at \<hl\> Levi's Stadium \<hl\> in the San Francisco Bay Area at Santa Clara, California. As this was the 50th Super Bowl, the league emphasized the "golden anniversary" with various gold-themed initiatives, as well as temporarily suspending the tradition of naming each Super Bowl game with Roman numerals (under which the game would have been known as "Super Bowl L"), so that the logo could prominently feature the Arabic numerals 50.
- **Reference:** What stadium did Super Bowl 50 take place in?
- **Prediction:** Where was the game played on February 7, 2016?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 8. 56d600e31c85041400946eb0 (ROUGE-L 0.00)

- **Answer:** Denver Broncos
- **Window:** Super Bowl 50 was an American football game to determine the champion of the National Football League (NFL) for the 2015 season. The American Football Conference (AFC) champion \<hl\> Denver Broncos \<hl\> defeated the National Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California.
- **Reference:** Which team won Super Bowl 50.
- **Prediction:** Who was the AFC champion in 2015?
- **Signals:** wh\_mismatch (which -\> who)
- **Category:** 

### 9. 56d6ee6e0d65d21400198257 (ROUGE-L 0.00)

- **Answer:** San Francisco
- **Window:** The league eventually narrowed the bids to three sites: New Orleans' Mercedes-Benz Superdome, Miami's Sun Life Stadium, and the \<hl\> San Francisco \<hl\> Bay Area's Levi's Stadium.
- **Reference:** What was the third city that was considered?
- **Prediction:** Where is Levi's Stadium located?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 10. 56de15104396321400ee25b7 (ROUGE-L 0.00)

- **Answer:** Deabolis
- **Window:** A few years after the First Crusade, in 1107, the Normans under the command of Bohemond, Robert's son, landed in Valona and besieged Dyrrachium using the most sophisticated military equipment of the time, but to no avail. Meanwhile, they occupied Petrela, the citadel of Mili at the banks of the river \<hl\> Deabolis \<hl\> , Gllavenica (Ballsh), Kanina and Jericho. This time, the Albanians sided with the Normans, dissatisfied by the heavy taxes the Byzantines had imposed upon them.
- **Reference:** Where did the Normans and Byzantines sign the peace treaty?
- **Prediction:** What river was Petrela on?
- **Signals:** wh\_mismatch (where -\> what)
- **Category:** 

### 11. 56de40da4396321400ee270a (ROUGE-L 0.00)

- **Answer:** Guy de Lusignan
- **Window:** Various princes of the Holy Land arrived in Limassol at the same time, in particular \<hl\> Guy de Lusignan \<hl\> . All declared their support for Richard provided that he support Guy against his rival Conrad of Montferrat.
- **Reference:** Who led Richard's troops when Cyprus was conquered?
- **Prediction:** Which Prince of the Holy Land arrived in Limassol at the same time?
- **Signals:** wh\_mismatch (who -\> which), long (length ratio 1.62)
- **Category:** 

### 12. 56e057e1231d4119001ac044 (ROUGE-L 0.00)

- **Answer:** American Institute of Electrical Engineers
- **Window:** In 1888, the editor of Electrical World magazine, Thomas Commerford Martin (a friend and publicist), arranged for Tesla to demonstrate his alternating current system, including his induction motor, at the \<hl\> American Institute of Electrical Engineers \<hl\> (now IEEE). Engineers working for the Westinghouse Electric & Manufacturing Company reported to George Westinghouse that Tesla had a viable AC motor and related power system — something for which Westinghouse had been trying to secure patents.
- **Reference:** What is the IEEE?
- **Prediction:** Where did Thomas Commerford Martin arrange for Tesla to demonstrate his alternating current system?
- **Signals:** wh\_mismatch (what -\> where), long (length ratio 3.50)
- **Category:** 

### 13. 56e0812c231d4119001ac214 (ROUGE-L 0.00)

- **Answer:** Niagara Falls
- **Window:** In 1893 Richard Dean Adams, who headed up the \<hl\> Niagara Falls \<hl\> Cataract Construction Company sought Tesla's opinion on what system would be best to transmit power generated at the falls. Over several years there had been a series of proposals and open competitions on how best to utilize power generated by the falls with many systems being proposed by several US and European companies including two-phase and three-phase AC, high-voltage DC, and even compressed air.
- **Reference:** What landmark was Tesla asked about in regards to electricity in 1893?
- **Prediction:** Where did Richard Dean Adams head up the Cataract Construction Company?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 14. 56e10296cd28a01900c67425 (ROUGE-L 0.00)

- **Answer:** Marconi successfully transmitted the letter S from England to Newfoundland
- **Window:** In December 1901, \<hl\> Marconi successfully transmitted the letter S from England to Newfoundland \<hl\> , terminating Tesla's relationship with Morgan.\[improper synthesis?\] Over the next five years, Tesla wrote over 50 letters to Morgan, pleading for and demanding additional funding to complete the construction of Wardenclyffe.
- **Reference:** What happened in 1901?
- **Prediction:** How did Marconi transfer the letter S from England to Newfoundland?
- **Signals:** wh\_mismatch (what -\> how), long (length ratio 2.75)
- **Category:** 

### 15. 56e1c3e1e3433e1400423149 (ROUGE-L 0.00)

- **Answer:** bounding
- **Window:** Many important complexity classes can be defined by \<hl\> bounding \<hl\> the time or space used by the algorithm. Some important complexity classes of decision problems defined in this manner are the following:
- **Reference:** What function is used by algorithms to define measurements like time or space?
- **Prediction:** How can many important complexity classes be defined?
- **Signals:** wh\_mismatch (what -\> how)
- **Category:** 

### 16. 56e202e9e3433e1400423244 (ROUGE-L 0.00)

- **Answer:** 1965
- **Window:** As Fortnow & Homer (2003) point out, the beginning of systematic studies in computational complexity is attributed to the seminal paper "On the Computational Complexity of Algorithms" by Juris Hartmanis and Richard Stearns ( \<hl\> 1965 \<hl\> ), which laid out the definitions of time and space complexity and proved the hierarchy theorems. Also, in 1965 Edmonds defined a "good" algorithm as one with running time bounded by a polynomial of the input size.
- **Reference:** In what year did Edmond's characterize a "good" algorithm?
- **Prediction:** When was the paper "On the Computational Complexity of Algorithms" published?
- **Signals:** wh\_mismatch (what -\> when)
- **Category:** 

### 17. 56e74e4800c9c71400d76f79 (ROUGE-L 0.00)

- **Answer:** teachers
- **Window:** There are a variety of bodies designed to instill, preserve and update the knowledge and professional standing of \<hl\> teachers \<hl\> . Around the world many governments operate teacher's colleges, which are generally established to serve and protect the public interest through certifying, governing and enforcing the standards of practice for the teaching profession.
- **Reference:** Who is taught at teacher's colleges?
- **Prediction:** What are a variety of bodies designed to instill, preserve and update the knowledge and professional standing of?
- **Signals:** wh\_mismatch (who -\> what), long (length ratio 3.00)
- **Category:** 

### 18. 56e759bb00c9c71400d77002 (ROUGE-L 0.00)

- **Answer:** School corporal punishment
- **Window:** Official corporal punishment, often by caning, remains commonplace in schools in some Asian, African and Caribbean countries. For details of individual countries see \<hl\> School corporal punishment \<hl\> .
- **Reference:** Where can you find more information on a country's practices?
- **Prediction:** For details of individual countries, see what?
- **Signals:** wh\_mismatch (where -\> what)
- **Category:** 

### 19. 56e75f5500c9c71400d7703e (ROUGE-L 0.00)

- **Answer:** motivated students
- **Window:** Where school class sizes are typically 40 to 50 students, maintaining order in the classroom can divert the teacher from instruction, leaving little opportunity for concentration and focus on what is being taught. In response, teachers may concentrate their attention on \<hl\> motivated students \<hl\> , ignoring attention-seeking and disruptive students. The result of this is that motivated students, facing demanding university entrance examinations, receive disproportionate resources.
- **Reference:** Who ends up getting more of the teacher's resources in this scenario?
- **Prediction:** What do teachers focus their attention on?
- **Signals:** wh\_mismatch (who -\> what)
- **Category:** 

### 20. 56e768ce37bdd419002c3f67 (ROUGE-L 0.00)

- **Answer:** United States
- **Window:** In the \<hl\> United States \<hl\> especially, several high-profile cases such as Debra LaFave, Pamela Rogers, and Mary Kay Letourneau have caused increased scrutiny on teacher misconduct.
- **Reference:** Where has there been very well-known cases of teacher misconduct?
- **Prediction:** In what country did Debra LaFave, Pamela Rogers, and Mary Kay Letourneau cause more scrutiny?
- **Signals:** wh\_mismatch (where -\> what)
- **Category:** 

### 21. 56e775ec00c9c71400d7715c (ROUGE-L 0.00)

- **Answer:** General Teaching Council for Scotland
- **Window:** In Scotland, anyone wishing to teach must be registered with the \<hl\> General Teaching Council for Scotland \<hl\> (GTCS). Teaching in Scotland is an all graduate profession and the normal route for graduates wishing to teach is to complete a programme of Initial Teacher Education (ITE) at one of the seven Scottish Universities who offer these courses.
- **Reference:** With whom must someone who wants to teach register?
- **Prediction:** What does GTCS stand for?
- **Signals:** wh\_mismatch (who -\> what)
- **Category:** 

### 22. 56e77b8c00c9c71400d77196 (ROUGE-L 0.00)

- **Answer:** Protestant
- **Window:** There are many forms of spiritual or religious teachers in Christianity, across all three major traditions - (Roman) Catholic, (Eastern) Orthodox Catholic, and \<hl\> Protestant \<hl\> /Non-Denominational, with a stronger tradition of spiritual formation in the more historic and authoritarian/hierarchical Christian traditions with a long tradition of "discernment of spirits", of vocations, and other aspects of spiritual life, especially the Roman and Orthodox Catholic Churches. These positions include: the honoured but informal position of starets or elder - a man (or, less often, woman), often a monastic, considered to be graced by God with certain gifts for the guidance of souls and the detection and correction of prelest (spiritual pride or deception) - who acts as a spiritual guide or father in the Orthodox Catholic tradition, especially Russian Orthodoxy (see Optina Monastery, which had a long line of said starets); the Priest or Confessor in Roman Catholicism, who is often a man in Holy Orders but may be a monastic or other person respected for his spiritual accomplishments or acumen (even the Pope of Rome has a Confessor, who is not always a bishop, and, due to the hierarchical structure of the Roman Church, can not be his equal in authority), which is often a semi-official to official position, as opposed to the unofficial positions of spiritual guides in the Orthodox Catholic and Protestant traditions; and the almost-exclusively informal arrangements (generally formal only in members who are under some form of church discipline) of mentorship (both of adults and children, in the latter case often a youth pastor) in the Protestant and Non-Denominational traditions, which boundaries can be blurred with the more typically Roman "confessor" position in some of the more historic and conservative Reformation Churches, such as some of the Lutheran and Anglican.
- **Reference:** Which denomination has more of an individualistic streak?
- **Prediction:** What is another name for Non-Denominational?
- **Signals:** wh\_mismatch (which -\> what)
- **Category:** 

### 23. 56f8046faef2371900625d71 (ROUGE-L 0.00)

- **Answer:** Tetzel
- **Window:** However, this oft-quoted saying of \<hl\> Tetzel \<hl\> was by no means representative of contemporary Catholic teaching on indulgences, but rather a reflection of his capacity to exaggerate. Yet if Tetzel overstated the matter in regard to indulgences for the dead, his teaching on indulgences for the living was in line with Catholic dogma of the time.
- **Reference:** Whose saying about freeing souls from purgatory was often quoted?
- **Prediction:** Who said that indulgences for the living were in line with Catholic dogma of the time?
- **Signals:** wh\_mismatch (None -\> who), long (length ratio 1.60)
- **Category:** 

### 24. 56f8541da6d7ea1400e17577 (ROUGE-L 0.00)

- **Answer:** 13 June 1525
- **Window:** On \<hl\> 13 June 1525 \<hl\> , the couple was engaged with Johannes Bugenhagen, Justus Jonas, Johannes Apel, Philipp Melanchthon and Lucas Cranach the Elder and his wife as witnesses. On the evening of the same day, the couple was married by Bugenhagen.
- **Reference:** When were Luther and his prospective bride engaged?
- **Prediction:** On what date was the marriage of the couple?
- **Signals:** wh\_mismatch (when -\> what)
- **Category:** 

### 25. 56f8575aaef2371900625ffe (ROUGE-L 0.00)

- **Answer:** former monastery
- **Window:** Luther and his wife moved into a \<hl\> former monastery \<hl\> , "The Black Cloister," a wedding present from the new elector John the Steadfast (1525–32). They embarked on what appeared to have been a happy and successful marriage, though money was often short.
- **Reference:** What was the Black Cloister?
- **Prediction:** Where did Luther and his wife move into?
- **Signals:** wh\_mismatch (what -\> where), long (length ratio 1.60)
- **Category:** 

### 26. 56f86b44a6d7ea1400e175f9 (ROUGE-L 0.00)

- **Answer:** Faith alone
- **Window:** For in that very passage he is dealing with the main point of Christian doctrine, namely, that we are justified by faith in Christ without any works of the Law. ... But when works are so completely cut away – and that must mean that faith alone justifies – whoever would speak plainly and clearly about this cutting away of works will have to say, ' \<hl\> Faith alone \<hl\> justifies us, and not works'."
- **Reference:** According to Luther what justifies us?
- **Prediction:** Who would speak clearly and clearly about the cutting away of works?
- **Signals:** wh\_mismatch (what -\> who), repeated\_word (clearly), long (length ratio 2.00)
- **Category:** 

### 27. 56f881e3a6d7ea1400e176f5 (ROUGE-L 0.00)

- **Answer:** 1707
- **Window:** Luther's hymns inspired composers to write music. Johann Sebastian Bach included several verses as chorales in his cantatas and based chorale cantatas entirely on them, namely Christ lag in Todes Banden, BWV 4, as early as possibly \<hl\> 1707 \<hl\> , in his second annual cycle (1724 to 1725) Ach Gott, vom Himmel sieh darein, BWV 2, Christ unser Herr zum Jordan kam, BWV 7, Nun komm, der Heiden Heiland, BWV 62, Gelobet seist du, Jesu Christ, BWV 91, and Aus tiefer Not schrei ich zu dir, BWV 38, later Ein feste Burg ist unser Gott, BWV 80, and in 1735 Wär Gott nicht mit uns diese Zeit, BWV 14.
- **Reference:** What is the earliest that Bach began using Luther hymns?
- **Prediction:** When was Christ lag in Todes Banden?
- **Signals:** wh\_mismatch (what -\> when)
- **Category:** 

### 28. 56f897059b226e1400dd0c61 (ROUGE-L 0.00)

- **Answer:** 1543
- **Window:** In his later years, Luther grew more hostile toward the Jews, writing against them with the kind of venom he had already unleashed on the Anabaptists, Zwinglianism, and the papacy. His \<hl\> 1543 \<hl\> treatise Von den Juden und ihren Lügen (On the Jews and Their Lies) took its place among other anti-Jewish literature of the times, although historians acknowledge that this treatise was particularly extreme, even by the standards of sixteenth century Europe. In it, he takes a hardline against Judaism, writing that synagogues and Jewish homes should be destroyed, their money confiscated, and liberty curtailed.
- **Reference:** When did Luther write an extreme treatise against the Jews?
- **Prediction:** In what year was Von den Juden und ihren Lügen published?
- **Signals:** wh\_mismatch (when -\> what)
- **Category:** 

### 29. 56f8a2969e9bad19000a022e (ROUGE-L 0.00)

- **Answer:** theses against Agricola
- **Window:** These theses asserted that the law is no longer to be taught to Christians but belonged only to city hall. Luther responded to these theses with six series of \<hl\> theses against Agricola \<hl\> and the antinomians, four of which became the basis for disputations between 1538 and 1540. He also responded to these assertions in other writings, such as his 1539 open letter to C. Güttel Against the Antinomians, and his book On the Councils and the Church from the same year.
- **Reference:** How did Luther respond to Agricola?
- **Prediction:** What was the basis for disputations between 1538 and 1540?
- **Signals:** wh\_mismatch (how -\> what), long (length ratio 1.67)
- **Category:** 

### 30. 56f8bd509b226e1400dd0ef0 (ROUGE-L 0.00)

- **Answer:** Muslims) and Catholics
- **Window:** Some scholars, such as Mark U. Edwards in his book Luther's Last Battles: Politics and Polemics 1531–46 (1983), suggest that since Luther's increasingly antisemitic views developed during the years his health deteriorated, it is possible they were at least partly the product of a declining state of mind. Edwards also comments that Luther often deliberately used "vulgarity and violence" for effect, both in his writings condemning the Jews and in diatribes against "Turks" ( \<hl\> Muslims) and Catholics \<hl\> .
- **Reference:** Who else did Luther use violent rhetoric towards?
- **Prediction:** What are "Turks"?
- **Signals:** wh\_mismatch (who -\> what), short (length ratio 0.38)
- **Category:** 

## 30 random examples (seed 42)

### 1. 5737898f1c45671900574499 (ROUGE-L 26.09)

- **Answer:** Albert Einstein
- **Window:** Some astrophysicists predicted the existence of another planet (Vulcan) that would explain the discrepancies; however, despite some early indications, no such planet could be found. When \<hl\> Albert Einstein \<hl\> formulated his theory of general relativity (GR) he turned his attention to the problem of Mercury's orbit and found that his theory added a correction, which could account for the discrepancy. This was the first time that Newton's Theory of Gravity had been shown to be less correct than an alternative.
- **Reference:** Who first showed that Newton's Theory of Gravity was not as correct as another theory?
- **Prediction:** Who formulated the theory of general relativity?
- **Signals:** short (length ratio 0.47)
- **Category:** 

### 2. 56e1ddfce3433e14004231d8 (ROUGE-L 50.00)

- **Answer:** US$1,000,000
- **Window:** The P versus NP problem is one of the Millennium Prize Problems proposed by the Clay Mathematics Institute. There is a \<hl\> US$1,000,000 \<hl\> prize for resolving the problem.
- **Reference:** What is the prize offered for finding a solution to P=NP?
- **Prediction:** How much is the prize for solving the P versus NP problem?
- **Signals:** wh\_mismatch (what -\> how much)
- **Category:** 

### 3. 56bf48cc3aeaaa14008c95af (ROUGE-L 35.29)

- **Answer:** white
- **Window:** As the designated home team in the annual rotation between AFC and NFC teams, the Broncos elected to wear their road \<hl\> white \<hl\> jerseys with matching white pants. Elway stated, "We've had Super Bowl success in our white uniforms."
- **Reference:** What color were the Bronco's uniforms in Super Bowl 50?
- **Prediction:** What color are the Broncos' jerseys?
- **Signals:** none
- **Category:** 

### 4. 5726400589a1e219009ac5f2 (ROUGE-L 42.86)

- **Answer:** 100–150 species
- **Window:** In favorable circumstances, ctenophores can eat ten times their own weight in a day. Only \<hl\> 100–150 species \<hl\> have been validated, and possibly another 25 have not been fully described and named. The textbook examples are cydippids with egg-shaped bodies and a pair of retractable tentacles fringed with tentilla ("little tentacles") that are covered with colloblasts, sticky cells that capture prey.
- **Reference:** How many different species of ctenohore are there?
- **Prediction:** How many species have been validated?
- **Signals:** none
- **Category:** 

### 5. 5725e44238643c19005ace36 (ROUGE-L 35.71)

- **Answer:** Surveyor 3
- **Window:** In November 1969, Gemini veteran Charles "Pete" Conrad and rookie Alan L. Bean made a precision landing on Apollo 12 within walking distance of the \<hl\> Surveyor 3 \<hl\> unmanned lunar probe, which had landed in April 1967 on the Ocean of Storms. The Command Module Pilot was Gemini veteran Richard F. Gordon, Jr. Conrad and Bean carried the first lunar surface color television camera, but it was damaged when accidentally pointed into the Sun.
- **Reference:** Which lunar probe was near the Apollo 12 crew's landing site?
- **Prediction:** What was the name of the unmanned lunar probe that landed on the Apollo 12 mission?
- **Signals:** wh\_mismatch (which -\> what)
- **Category:** 

### 6. 571ccfbadd7acb1400e4c164 (ROUGE-L 30.00)

- **Answer:** water
- **Window:** Oxygen gas can also be produced through electrolysis of \<hl\> water \<hl\> into molecular oxygen and hydrogen. DC electricity must be used: if AC is used, the gases in each limb consist of hydrogen and oxygen in the explosive ratio 2:1.
- **Reference:** Electrolysis of what can be used to produce oxygen and hydrogen?
- **Prediction:** Oxygen gas can be produced through electrolysis of what?
- **Signals:** none
- **Category:** 

### 7. 56f827caa6d7ea1400e1743a (ROUGE-L 50.00)

- **Answer:** 25 May 1521
- **Window:** Over the next five days, private conferences were held to determine Luther's fate. The Emperor presented the final draft of the Edict of Worms on \<hl\> 25 May 1521 \<hl\> , declaring Luther an outlaw, banning his literature, and requiring his arrest: "We want him to be apprehended and punished as a notorious heretic." It also made it a crime for anyone in Germany to give Luther food or shelter.
- **Reference:** When was the Edict of Worms presented?
- **Prediction:** When did the Emperor present the final draft of the Edict of Worms?
- **Signals:** long (length ratio 1.86)
- **Category:** 

### 8. 56e127bccd28a01900c6765f (ROUGE-L 26.67)

- **Answer:** more than 70
- **Window:** The cover caption "All the world's his power house" noted his contribution to electrical power generation. He received congratulatory letters from \<hl\> more than 70 \<hl\> pioneers in science and engineering, including Albert Einstein.
- **Reference:** How many other important people sent letters?
- **Prediction:** How many scientists and engineers congratulated Albert Einstein?
- **Signals:** none
- **Category:** 

### 9. 572976cfaf94a219006aa495 (ROUGE-L 26.67)

- **Answer:** it has trouble crossing membranes to get to where it is needed
- **Window:** Chloroplasts alone make almost all of a plant cell's amino acids in their stroma except the sulfur-containing ones like cysteine and methionine. Cysteine is made in the chloroplast (the proplastid too) but it is also synthesized in the cytosol and mitochondria, probably because \<hl\> it has trouble crossing membranes to get to where it is needed \<hl\> . The chloroplast is known to make the precursors to methionine but it is unclear whether the organelle carries out the last leg of the pathway or if it happens in the cytosol.
- **Reference:** What is the problem with cysteine?
- **Prediction:** Why is cysteine synthesized in the cytosol and mitochondria?
- **Signals:** wh\_mismatch (what -\> why)
- **Category:** 

### 10. 56e0f32d231d4119001ac4cb (ROUGE-L 16.00)

- **Answer:** X-ray image
- **Window:** What can I say?" Tesla may have inadvertently captured an \<hl\> X-ray image \<hl\> —predating, by a few weeks, Wilhelm Röntgen's December 1895 announcement of the discovery of x-rays—when he tried to photograph Mark Twain illuminated by a Geissler tube, an earlier type of gas discharge tube. The only thing captured in the image was the metal locking screw on the camera lens.:134
- **Reference:** What type of image was Tesla thought to have accidentally taken a week prior to the announcement of its discovery?
- **Prediction:** What did Tesla inadvertently capture?
- **Signals:** short (length ratio 0.25)
- **Category:** 

### 11. 5730035e04bcaa1900d77003 (ROUGE-L 100.00)

- **Answer:** Hassan al Banna
- **Window:** Roughly contemporaneous with Maududi was the founding of the Muslim Brotherhood in Ismailiyah, Egypt in 1928 by \<hl\> Hassan al Banna \<hl\> . His was arguably the first, largest and most influential modern Islamic political/religious organization.
- **Reference:** Who founded the Muslim Brotherhood?
- **Prediction:** Who founded the Muslim Brotherhood?
- **Signals:** none
- **Category:** 

### 12. 57273d8bf1498d1400e8f500 (ROUGE-L 100.00)

- **Answer:** heavy/highway, heavy civil or heavy engineering
- **Window:** Building construction is usually further divided into residential and non-residential (commercial/institutional). Infrastructure is often called \<hl\> heavy/highway, heavy civil or heavy engineering \<hl\> . It includes large public works, dams, bridges, highways, water/wastewater and utility distribution.
- **Reference:** Infrastructure is often called what?
- **Prediction:** Infrastructure is often called what?
- **Signals:** none
- **Category:** 

### 13. 56d71d150d65d2140019836f (ROUGE-L 35.71)

- **Answer:** 25 percent
- **Window:** The Super Bowl 50 Host Committee has vowed to be "the most giving Super Bowl ever", and will dedicate \<hl\> 25 percent \<hl\> of all money it raises for philanthropic causes in the Bay Area. The committee created the 50 fund as its philanthropic initiative and focuses on providing grants to aid with youth development, community investment and sustainable environments.
- **Reference:** How many will the host committee dedicate to local charities?
- **Prediction:** How much of the money that the Super Bowl 50 Host Committee raises will go to philanthropic causes?
- **Signals:** wh\_mismatch (how many -\> how much), long (length ratio 1.80)
- **Category:** 

### 14. 56bebde53aeaaa14008c9338 (ROUGE-L 0.00)

- **Answer:** San Jose
- **Window:** The game's media day, which was typically held on the Tuesday afternoon prior to the game, was moved to the Monday evening and re-branded as Super Bowl Opening Night. The event was held on February 1, 2016 at SAP Center in \<hl\> San Jose \<hl\> . Alongside the traditional media availabilities, the event featured an opening ceremony with player introductions on a replica of the Golden Gate Bridge.
- **Reference:** In what city is SAP Center located?
- **Prediction:** Where was the Super Bowl Opening Night event held?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 15. 56e10b6ee3433e1400422b25 (ROUGE-L 9.52)

- **Answer:** VTOL aircraft
- **Window:** In 1928, Tesla received his last patent, U.S. Patent 1,655,114, for a biplane capable of taking off vertically ( \<hl\> VTOL aircraft \<hl\> ) and then be "gradually tilted through manipulation of the elevator devices" in flight until it was flying like a conventional plane. Tesla thought the plane would sell for less than $1,000.:251 Although the aircraft was probably impractical, it may be the earliest known design for what became the tiltrotor/tilt-wing concept as well as the earliest proposal for the use of turbine engines in rotor aircraft.\[improper synthesis?\]
- **Reference:** For what invention was U.S. Patent 1,655,114 granted?
- **Prediction:** What is a biplane capable of taking off vertically called?
- **Signals:** none
- **Category:** 

### 16. 571c91c8dd7acb1400e4c10e (ROUGE-L 36.36)

- **Answer:** cellular respiration
- **Window:** O2 has a bond length of 121 pm and a bond energy of 498 kJ·mol−1, which is smaller than the energy of other double bonds or pairs of single bonds in the biosphere and responsible for the exothermic reaction of O2 with any organic molecule. Due to its energy content, O2 is used by complex forms of life, such as animals, in \<hl\> cellular respiration \<hl\> (see Biological role). Other aspects of O
2 are covered in the remainder of this article.
- **Reference:** For what purpose is oxygen used by animal life?
- **Prediction:** O2 is used by complex forms of life, such as animals, in what?
- **Signals:** none
- **Category:** 

### 17. 57265bdfdd62a815002e82a0 (ROUGE-L 32.00)

- **Answer:** 1985
- **Window:** The Dodge Omni / Plymouth Horizon from Chrysler, the Ford Fiesta and the Chevrolet Chevette all had four-cylinder engines and room for at least four passengers by the late 1970s. By \<hl\> 1985 \<hl\> , the average American vehicle moved 17.4 miles per gallon, compared to 13.5 in 1970. The improvements stayed even though the price of a barrel of oil remained constant at $12 from 1974 to 1979.
- **Reference:** By which year did the American cars mpg start to improve?
- **Prediction:** In what year did the average American vehicle move 17.4 miles per gallon?
- **Signals:** wh\_mismatch (which -\> what)
- **Category:** 

### 18. 5728809f2ca10214002da40f (ROUGE-L 33.33)

- **Answer:** Calendar for Fixing the Seasons
- **Window:** Gou derived a cubic interpolation formula for his astronomical calculations. His calendar, the Shoushi Li (授時暦) or \<hl\> Calendar for Fixing the Seasons \<hl\> , was disseminated in 1281 as the official calendar of the Yuan dynasty. The calendar may have been influenced solely by the work of Song dynasty astronomer Shen Kuo or possibly by the work of Arab astronomers.
- **Reference:** What was the English name of Gou's calendar?
- **Prediction:** What is another name for the Shoushi Li calendar?
- **Signals:** none
- **Category:** 

### 19. 573092088ab72b1400f9c598 (ROUGE-L 26.09)

- **Answer:** Ethiopian
- **Window:** Historically recognized Muslim empires number in the dozens. Sub-Saharan Africa has also featured dozens of empires that predate the European colonial era, for example the \<hl\> Ethiopian \<hl\> Empire, Oyo Empire, Asante Union, Luba Empire, Lunda Empire, and Mutapa Empire. The Americas during the pre-Columbian era also had large empires such as the Aztec Empire and the Incan Empire.
- **Reference:** Which is older the British Empire or the Ethiopian Empire?
- **Prediction:** What is an example of an empire that predates the European colonial era?
- **Signals:** wh\_mismatch (which -\> what)
- **Category:** 

### 20. 56bebbbf3aeaaa14008c9317 (ROUGE-L 90.91)

- **Answer:** Jaime Weston
- **Window:** On June 4, 2014, the NFL announced that the practice of branding Super Bowl games with Roman numerals, a practice established at Super Bowl V, would be temporarily suspended, and that the game would be named using Arabic numerals as Super Bowl 50 as opposed to Super Bowl L. The use of Roman numerals will be reinstated for Super Bowl LI. \<hl\> Jaime Weston \<hl\> , the league's vice president of brand and creative, explained that a primary reason for the change was the difficulty of designing an aesthetically pleasing logo with the letter "L" using the standardized logo template introduced at Super Bowl XLV. The logo also deviates from the template by featuring large numerals, colored in gold, behind the Vince Lombardi Trophy, instead of underneath and in silver as in the standard logo.
- **Reference:** Who is the NFL's vice president of brand and creative?
- **Prediction:** Who is the league's vice president of brand and creative?
- **Signals:** none
- **Category:** 

### 21. 572fe92204bcaa1900d76e96 (ROUGE-L 33.33)

- **Answer:** Lindau
- **Window:** But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water. The flow reappears on the surface at the northern (German) shore of the lake, off the island of \<hl\> Lindau \<hl\> . The water then follows the northern shore until Hagnau am Bodensee.
- **Reference:** What island does the cold water flow of the Rhine and Lake Constance flow to?
- **Prediction:** Where is the northern shore of the lake located?
- **Signals:** wh\_mismatch (what -\> where)
- **Category:** 

### 22. 57112686b654c5140001fbd7 (ROUGE-L 71.43)

- **Answer:** external combustion
- **Window:** Steam engines are \<hl\> external combustion \<hl\> engines, where the working fluid is separate from the combustion products. Non-combustion heat sources such as solar power, nuclear power or geothermal energy may be used.
- **Reference:** What types of engines are steam engines?
- **Prediction:** What type of engine are steam engines?
- **Signals:** none
- **Category:** 

### 23. 572976791d046914007794af (ROUGE-L 38.10)

- **Answer:** add O2 instead of CO2 to RuBP
- **Window:** Photorespiration can occur when the oxygen concentration is too high. Rubisco cannot distinguish between oxygen and carbon dioxide very well, so it can accidentally \<hl\> add O2 instead of CO2 to RuBP \<hl\> . This process reduces the efficiency of photosynthesis—it consumes ATP and oxygen, releases CO2, and produces no sugar.
- **Reference:** What can rubisco do by mistake?
- **Prediction:** What can Rubisco accidentally do when it can't distinguish between oxygen and carbon dioxide?
- **Signals:** long (length ratio 2.33)
- **Category:** 

### 24. 5728eef92ca10214002daab2 (ROUGE-L 8.33)

- **Answer:** solidarity
- **Window:** Sometimes the prosecution proposes a plea bargain to civil disobedients, as in the case of the Camden 28, in which the defendants were offered an opportunity to plead guilty to one misdemeanor count and receive no jail time. In some mass arrest situations, the activists decide to use \<hl\> solidarity \<hl\> tactics to secure the same plea bargain for everyone. But some activists have opted to enter a blind plea, pleading guilty without any plea agreement in place.
- **Reference:** When many people are arrested, what is a common tactic negotiating?
- **Prediction:** What tactics do activists use to secure the same plea bargain for everyone?
- **Signals:** wh\_mismatch (when -\> what)
- **Category:** 

### 25. 571cb010dd7acb1400e4c12c (ROUGE-L 33.33)

- **Answer:** Carotenoids
- **Window:** It is also produced in the troposphere by the photolysis of ozone by light of short wavelength, and by the immune system as a source of active oxygen. \<hl\> Carotenoids \<hl\> in photosynthetic organisms (and possibly also in animals) play a major role in absorbing energy from singlet oxygen and converting it to the unexcited ground state before it can cause harm to tissues.
- **Reference:** What objects in organisms absorb singlet oxygen to prevent harm?
- **Prediction:** What is a major role in absorbing energy from singlet oxygen and converting it to the unexcited ground state before it can cause harm to tissues?
- **Signals:** long (length ratio 2.60)
- **Category:** 

### 26. 5727ec062ca10214002d99b8 (ROUGE-L 19.05)

- **Answer:** business is chronically understaffed
- **Window:** Markets, by themselves, even when they are stable, often lead to high levels of inequality, outcomes that are widely viewed as unfair." Employers who offer a below market wage will find that their \<hl\> business is chronically understaffed \<hl\> . Their competitors will take advantage of the situation by offering a higher wage the best of their labor.
- **Reference:** What happens when business underpays their workers?
- **Prediction:** What will an employer who offers a below market wage find about their business?
- **Signals:** long (length ratio 2.00)
- **Category:** 

### 27. 572fffb1b2c2fd14005686fa (ROUGE-L 35.71)

- **Answer:** crowd out
- **Window:** Iqbal expressed fears that not only would secularism and secular nationalism weaken the spiritual foundations of Islam and Muslim society, but that India's Hindu-majority population would \<hl\> crowd out \<hl\> Muslim heritage, culture and political influence. In his travels to Egypt, Afghanistan, Palestine and Syria, he promoted ideas of greater Islamic political co-operation and unity, calling for the shedding of nationalist differences.
- **Reference:** Iqbal worried that India's mostly Hindu population would do what to Muslim heritage and culture?
- **Prediction:** What did Iqbal fear would happen to India's Hindu-majority population?
- **Signals:** none
- **Category:** 

### 28. 572648e8dd62a815002e8079 (ROUGE-L 50.00)

- **Answer:** comb-bearing
- **Window:** Most species have eight strips, called comb rows, that run the length of their bodies and bear comb-like bands of cilia, called "ctenes," stacked along the comb rows so that when the cilia beat, those of each comb touch the comb below. The name "ctenophora" means " \<hl\> comb-bearing \<hl\> ", from the Greek κτείς (stem-form κτεν-) meaning "comb" and the Greek suffix -φορος meaning "carrying".
- **Reference:** What does ctenophore mean in Greek?
- **Prediction:** What does the word "ctenophora" mean?
- **Signals:** none
- **Category:** 

### 29. 56be53b8acb8001400a50314 (ROUGE-L 70.59)

- **Answer:** Roger Goodell
- **Window:** In early 2012, NFL Commissioner \<hl\> Roger Goodell \<hl\> stated that the league planned to make the 50th Super Bowl "spectacular" and that it would be "an important game for us as a league".
- **Reference:** Who was the NFL Commissioner in early 2012?
- **Prediction:** Who was the commissioner of the NFL in 2012?
- **Signals:** none
- **Category:** 

### 30. 56f8cc399e9bad19000a0515 (ROUGE-L 21.05)

- **Answer:** frail
- **Window:** In the 1530s and 1540s, printed images of Luther that emphasized his monumental size were crucial to the spread of Protestantism. In contrast to images of \<hl\> frail \<hl\> Catholic saints, Luther was presented as a stout man with a "double chin, strong mouth, piercing deep-set eyes, fleshy face, and squat neck." He was shown to be physically imposing, an equal in stature to the secular German princes with whom he would join forces to spread Lutheranism.
- **Reference:** In contrast how were Catholic saints portrayed?
- **Prediction:** What type of Catholic saints were depicted in the 1530s and 1540s?
- **Signals:** wh\_mismatch (how -\> what), long (length ratio 1.71)
- **Category:** 
