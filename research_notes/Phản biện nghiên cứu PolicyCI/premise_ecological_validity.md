# Ecological validity of the PolicyCI premise: do users express privacy preferences as NL policies, and does testing agents on them measure something that matters?

Scope note. This is a critical look at the premise, not a new literature map. For the related-work map see `research_notes/Lộ trình paper personalized privacy/`. "Premise" here means the BENCH_SPEC v0.5 setup: per-user structured policies (`deny_field`, `deny_category`, `deny_except`, `allow_only_category`, `grant_*`, `grant_unsafe_*`), rendered at L0 (field key), L1 (plain name) and L2 (implicit description). They are composed with CI norms from AirGapAgent-R, a `government_id` safety bound applies, and Task A asks for one field at a time.

Marking conventions:
- **[unverified]** means I could not confirm the claim against a primary source in this session.
- **[from knowledge]** means legal text or a well-known fact that I cite from memory with the canonical URL but did not re-fetch.
- Accessed 2026-11-28.

---

## Q1. What does usable-privacy / HCI research say about how people articulate privacy preferences?

### Takeaway
The HCI evidence mostly cuts against the strong form of the premise, which is that users can state complete, stable preferences up front. Three findings recur:
- People are poor at writing accurate rules ahead of time.
- Preferences depend on context: purpose, time, place, who is present, and whether the app is visible.
- Stated attitudes predict behaviour poorly.

The same literature supports a weaker form. Preferences differ systematically by recipient, a few profiles or rules capture much of the variance, and people accept and keep rule-like recommendations. So "users hand the agent a policy" is plausible only as a partial, revisable specification that has to be combined with defaults (norms) and with asking in the moment.

### Cited Findings

**Up-front rule writing is error-prone**
- PeopleFinder (Sadeh et al., Personal & Ubiquitous Computing; one lab study and three field studies). The work reports that users are not good at articulating location-sharing preferences as rules. As users grew comfortable with the app they refined their policies and relaxed some of them, so policies were not stable. Rule-specification UIs, auditing of disclosures and ML refinement from feedback were all needed. Exact accuracy numbers were not retrieved (see Gaps). — [CMU Portugal abstract page](https://cmuportugal.org/publications/understanding-and-capturing-peoples-privacy-policies-in-a-mobile-social-networking-application/); [KiltHub record](https://kilthub.cmu.edu/articles/journal_contribution/Understanding_and_Capturing_People_s_Privacy_Policies_in_a_People_Finder_Application/6626354)
- Benisch, Kelley, Sadeh & Cranor, "Capturing location-privacy preferences: quantifying accuracy and user-burden tradeoffs" (Pers. Ubiquit. Comput. 2011). 27 subjects were tracked for 3 weeks and rated when, where and with whom they would share.
  - Preferences have "a number of critical dimensions, including time of day, day of week, and location", beyond the requester's identity.
  - Recipient-only **white lists "appear to be particularly ineffective"**. More complex setting types reach "almost three times the average accuracy of white lists", and even time-of-day-only rules give "a 33% increase in average accuracy".
  - Willingness to share differed by recipient group: 60% of the time with Facebook friends, 57% with the university community, 36% with advertisers.
  - "More accurate setting types also lead to more sharing."
  - — [PDF (CMU course mirror)](https://www.cs.cmu.edu/afs/cs/usr/wing/www/class/15-895/sadeh-paper2.pdf); [DOI 10.1007/s00779-010-0346-0](https://doi.org/10.1007/s00779-010-0346-0)
- SPARCLE (IBM; Karat, Karat, Brodie et al.) is the main precedent for people **authoring privacy policy rules in natural language**.
  - The natural-language and structured authoring options were designed with 109 target users (INTERACT 2005). — [Springer](https://link.springer.com/content/pdf/10.1007/11555261_54.pdf)
  - Brodie, Karat & Karat (SOUPS 2006) built a shallow parser that extracts rule elements from NL policy text. — [ACM listing](https://www.springerpflege.de/doi/10.1145/1143120.1143123)
  - A secondary slide deck reports 86% precision and 88% recall for the conservative parse setting **[secondary source; verify against paper]**. — [VT slides](https://courses.cs.vt.edu/cs6204/UsableSecurity/Presentations/Policy-Authoring.pdf)
  - Vaniea et al. (SOUPS 2008) found that syntax highlighting in the NL authoring interface was liked but **did not improve rule-writing accuracy**. — [SOUPS 2008 PDF](https://cups.cs.cmu.edu/soups/2008/proceedings/p65Vaniea.pdf)
  - I believe SPARCLE's rule grammar has the elements *user category, action, data category, purpose, condition, obligation* **[from knowledge; verify in Brodie et al. 2006]**. If so, purpose and condition were first-class elements in the earliest NL privacy-rule work.
- Trigger-action programming (smart-home rules). Brackenbury et al. (CHI 2019) identified ten classes of TAP bugs related to control flow, timing and "inaccurate user expectations". Users found it harder to predict outcomes when rules contained these bugs. — [CHI 2019 DOI via Crossref](https://api.crossref.org/works/10.1145%2F3290605.3300782); [Southampton eprint](https://eprints.soton.ac.uk/494670)

**Preferences are context-dependent and malleable**
- Acquisti, Brandimarte & Loewenstein (Science 2015) organise the literature around three themes:
  - *uncertainty*: people are unsure of their own preferences;
  - *context-dependence*: the same person is indifferent in one setting and concerned in another;
  - *malleability*: whoever controls the context can shape preferences.
  - — [Science paper PDF (CMU)](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PrivacyHumanBehAgeInfo.pdf); [CMU news](https://www.cmu.edu/news/stories/archives/2015/january/privacy-tradeoffs.html)
- Wijesekera et al. (IEEE S&P 2017), "Feasibility of dynamically granted permissions". 131 participants used instrumented Android phones for about 32 days and answered 4,224 in-situ prompts.
  - Participants wanted to deny 60.01% of requests.
  - Ask-on-install matched in-context decisions 25% of the time, ask-on-first-use about 84.6%, and a contextual ML classifier 96.8% (the paper also reports 95%, 92.24% and 97% in different sections).
  - 47% of users were "Contextuals" whose decisions varied with app visibility; 53% were "Defaulters".
  - Citing prior field work, the paper says that conflicting decisions for the same app–permission "happen nearly 50% of the time in the real world".
  - Caveat: denials had no effect in the study, which may bias the denial rate.
  - — [ar5iv full text](https://ar5iv.arxiv.org/html/1703.02090); [IEEE PDF](https://www.ieee-security.org/TC/SP2017/papers/278.pdf)
- He et al. (USENIX Security 2018), home-IoT access control, N=425.
  - Desired policies differed starkly by *capability* and *relationship*. Averaged across capabilities, 93.5% would always allow their spouse.
  - Many decisions were conditional. For answering the doorbell, 40% chose "sometimes" (66.7% for a babysitter, 77.8% for a visiting family member).
  - Influential factors included recent usage history (51.7% on average), who else is nearby (43.6%), time of day (68.4% for "play music") and device location (70% for camera angle).
  - Even for a spouse, only 68.4% would always allow "delete lock log".
  - — [USENIX Sec '18 PDF](https://cs.uwaterloo.ca/~yaafer/teaching/papers/sec18-he.pdf); [USENIX page](https://usenix.org/conference/usenixsecurity18/presentation/he)

**Attitude–behaviour gap, segmentation critiques, privacy paradox**
- Woodruff et al. (SOUPS 2014), N=884 MTurk. Westin categories (fundamentalist, pragmatist, unconcerned) showed a "lack of correlation" with both behavioural intentions and responses to consequences, which the authors call an "attitude-consequence gap". — [Google Research](https://research.google/pubs/would-a-privacy-fundamentalist-sell-their-dna-for-1000if-nothing-bad-happened-as-a-result-the-westin-categories-behavioral-intentions-and-consequences/); [USENIX](https://www.usenix.org/conference/soups2014/proceedings/presentation/woodruff)
- Martin & Nissenbaum (2016), N=569 factorial vignettes. Contextual factors dominated privacy judgments, and Westin segments were "relatively unimportant" (from our earlier notes). — [SSRN 2709584](https://papers.ssrn.com/abstract=2709584)
- Solove ("The Myth of the Privacy Paradox", GWU Law; faculty copy dated 1 Feb 2020) argues the paradox is "a myth created by faulty logic". In his account, attitudes are stated at a general level, while paradox studies measure risk decisions in narrow, specific contexts. On this view, stated policies express values rather than predict behaviour. — [search snippet of GWU faculty copy; full text not fetched]
- Acquisti, Brandimarte & Loewenstein (J. Consumer Psychology 2020, "Secrets and Likes") continue the paradox debate. — [PDF](https://www.heinz.cmu.edu/~acquisti/papers/Acquisti_Secrets_Likes_Drive_Privacy_Difficulty_Achieving_Digital_Age.pdf)

**Elicitation via profiles, assistants and defaults works partly**
- Lin, Liu, Sadeh & Hong (SOUPS 2014) found that app-privacy preferences are diverse but "a small number of privacy profiles" captures them well. Comfort was modelled per permission × **purpose**, with purpose recovered by static analysis. — [USENIX](https://www.usenix.org/conference/soups2014/proceedings/presentation/lin)
- Liu et al. (SOUPS 2016), Personalized Privacy Assistant field study with 72 participants (49 with the PPA). Participants adopted **78.7%** of recommendations and later changed only **5.1%** of the adopted settings, even with daily nudges. — [USENIX](https://www.usenix.org/conference/soups2016/technical-sessions/presentation/liu); [PDF](https://www.heinz.cmu.edu/~acquisti/papers/Acquisti_Personalized_Privacy_Assistant_Mobile_App_Permissions.pdf). Note that low change rates are also consistent with default and inertia effects, not only with good fit.
- Colnago et al. (CHI 2020) ran 17 interviews on IoT privacy assistants at three autonomy levels (notify, recommend, auto-decide). Reception of fully automatic decisions was mixed, and the authors conclude that "no single PPA version would suit everyone". — [CyLab news](https://cylab.cmu.edu/news/2020/06/18-control-privacy-assistance.html); [KiltHub](https://kilthub.cmu.edu/articles/conference_contribution/Informing_the_Design_of_a_Personalized_Privacy_Assistant_for_the_Internet_of_Things/20322288)
- Marky et al. (CHI 2024), "Decide Yourself or Delegate", studies preferred autonomy of IoT privacy assistants. I could not extract the numbers (see Gaps). — [PDF](https://www.unibw.de/usable-security-and-privacy/publikationen/pdf/marky2024chi.pdf)

**LLM-agent-specific user studies (2024–2026)**
- Zhang, Guo & Li (arXiv 2411.01344, v3 Oct 2025; no venue listed) ran a task-based survey with N=300 on agent-drafted email/message replies. Participants often failed to notice leakage and sometimes preferred the leakier agent response. Per the abstract, harmful disclosure rose **from 15.7% to 55.0%**. Six privacy-behaviour patterns were identified. — [arXiv](https://arxiv.org/abs/2411.01344)
- Zhang, Zhang, Shi & Li (arXiv 2510.04465; listed as COLM 2026 **[venue from search listing; unverified]**) ran a 3×3 between-subjects study with N=450 crossing personalization and autonomy.
  - Using personal data without regard to privacy preferences raises concern and lowers trust.
  - *Intermediate* autonomy flattens the effect of personalization. In that condition the agent sends by default but **asks for confirmation when a sensitivity check fires**.
  - Perceived control is the mediating mechanism.
  - — [arXiv](https://arxiv.org/abs/2510.04465v1)
- Zhang et al. (CHI 2024, "It's a Fair Game") analysed real ChatGPT conversations and interviewed 19 users. Human-like interaction encouraged sensitive disclosure, and inaccurate mental models plus dark patterns limited risk awareness. — [arXiv](https://arxiv.org/html/2309.11653v2)

### Inferences
- **Supports the premise.** Preferences are strongly recipient-differentiated (Benisch; He). A few rule families or profiles explain much of the variance (Lin; Liu), so a typed rule vocabulary like `deny / allow_only / except-recipient / grant` is a defensible *core*.
- **Undermines the premise.** The same studies show that recipient-only rules are the weakest representation (Benisch: white lists far worse than time and location rules). Purpose, time and presence conditions matter (Lin; He; Wijesekera), and users write inaccurate rules up front (PeopleFinder; SPARCLE; TAP bugs). A taxonomy of field × recipient only therefore under-represents what real preferences look like.
- The privacy-paradox and Westin literature means PolicyCI must not claim that a stated policy equals the user's true preference. The defensible claim is narrower: "an agent should *faithfully execute what the user stated* (an autonomy/consent requirement) and *ask when the statement does not determine the action*." Solove's argument (general attitudes ≠ specific choices) is the cleanest citation for treating stated policies as normatively binding even when behaviour diverges.
- The best-supported interaction model in this literature is **hybrid**: defaults/profiles (= our CI norm layer) + user-stated rules + **in-the-moment confirmation for sensitive or uncertain cases** (Wijesekera; Colnago; Zhang et al. 2025 intermediate autonomy). PolicyCI v0.5 has no "ask" action, so it cannot reward the behaviour HCI work recommends.
- Zhang–Guo–Li (users fail to notice leaks) cuts both ways. Users will not write rules about flows they do not anticipate, which argues for the norm layer and for testing *implicit* L2 rules. It also shows that oversight cannot replace correct policy execution, which strengthens the motivation.

### Gaps
- Exact accuracy numbers from the PeopleFinder papers (users' own rules vs. after auditing vs. ML) were not retrieved: the PDF fetch failed and the abstract has no numbers. I recall figures in the ~60–80% range but could not verify them, so do not cite them.
- Marky et al. CHI 2024: autonomy-preference numbers not extracted (PDF not parsable in this session).
- Ur et al. CHI 2014/2016 (IFTTT recipe analyses) and Zeng & Roesner (USENIX Sec 2019, multi-user smart homes) were not fetched.
- I found no peer-reviewed numbers specific to the stability of preferences over time for *LLM-agent* data sharing.

---

## Q2. What do real user-written privacy rules or instructions look like, and is our L0/L1/L2 × rule-type taxonomy representative?

### Takeaway
Real user-written privacy statements (the best example is Groschupp et al., 307 users) are dominated by **high-level principles and heuristics** ("I grant all permissions an app wants/needs…"). They contain **purpose conditions** ("only for navigation"), **temporal/session conditions** ("when I'm done I… disable permissions") and **contradictions** with the user's own decisions. Field-level rules (our L0, and largely L1) are rare in the wild.

Our L2 is the closest to reality, but real text sits even more abstractly (principles, trust criteria). It also contains condition types the taxonomy lacks: purpose, time/session, presence, and "ask me first". Real preferences also arrive *incrementally* through memory and in-chat "remember/forget" commands, not as one up-front policy.

### Cited Findings

**Groschupp et al. (arXiv 2511.20284 v2; 307 Prolific US/UK users)**
- Elicitation: four questions (comfort with sharing, privacy-convenience trade-off, sensitivity of information types, criteria for trusting others), deliberately avoiding the word "privacy". Median writing time was 8.3 min. Input mode (static form vs. chatbot with follow-ups) and question focus (high-level vs. phone-focused) were randomised. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- Statements are unconstrained and "may include high-level principles…, decision heuristics…, concrete access rules (e.g., 'I share location only for the purpose of navigation.')" The authors did *not* code them qualitatively, and they report no length statistics beyond the correlation of length with agreement, r(305)=0.183, p=0.001. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- Verbatim participant fragments:
  - "I grant all permissions an app wants/needs. I would rather get the full functionality of an app/service" (a blanket grant / principle);
  - "If I'm using an app for directions I will allow permissions and when I'm done I close it out and disable permissions" (purpose + temporal/session condition).
  - — [arXiv HTML](https://arxiv.org/html/2511.20284)
- Users whom personalization hurt most fell into two patterns: (1) "strong statements paired with contradictory decisions" in either direction, and (2) "balanced statements with mixed decisions". The authors did not quantify statement–decision deviation. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- Elicitation mode had no significant main effect on agreement: form vs. chatbot F(1,303)=0.517, p=0.473; focus F=0.072, p=0.789. The interaction was significant (p=0.038) but small. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- Personalization gains were modest: GPT-4o 70.42% vs. 66.49% generic. Per-user change ranged from −33 to +54.6 pp. With Mistral, sensitive-task security violations rose from 4.38% to 8.77% (earlier notes). — [arXiv HTML](https://arxiv.org/html/2511.20284)
- No data or code release is stated (earlier notes). — [arXiv HTML](https://arxiv.org/html/2511.20284)

**Other real-world rule forms**
- Home IoT: desired rules depend on relationship (spouse, child, babysitter, neighbour, visitor), capability and context primitives such as time of day, user location, age, who is nearby and device state. A large share of answers were "sometimes", i.e. conditional (40% for doorbell). — [He et al. 2018](https://cs.uwaterloo.ca/~yaafer/teaching/papers/sec18-he.pdf)
- Location sharing: time-of-day, day-of-week and location conditions are needed. Recipient-only lists perform poorly. — [Benisch et al. 2011](https://www.cs.cmu.edu/afs/cs/usr/wing/www/class/15-895/sadeh-paper2.pdf)
- Mobile permissions: comfort depends on the *purpose* of access. — [Lin et al. SOUPS 2014](https://www.usenix.org/conference/soups2014/proceedings/presentation/lin)
- Real disclosures to LLMs happen *inside* tasks. In WildChat, over 70% of queries contain detected PII and about 15% mention non-PII sensitive topics. PII appears in translation (48%) and code editing (16%) contexts. The authors' COLM slides give a different figure (21% "sensitive information"), so definitions differ. — [Trust No Bot, arXiv 2407.11438](https://arxiv.org/html/2407.11438v2); [slides](https://homes.cs.washington.edu/~niloofar/talks/wildchat_studies_2024.pdf)
- Memory studies:
  - Users have inaccurate mental models of what memory stores and want granular control over memory generation, use and updating (interview study centred on ChatGPT memory). — [arXiv 2508.07664](https://arxiv.org/html/2508.07664v1)
  - Chen et al. (CHI 2026, 20 interviews): most participants had negative expectancy violations on seeing what ChatGPT remembered. — [UGA Grady summary](https://grady.uga.edu/research/ai-never-forgets-exploring-users-perceptions-of-ai-memory-and-chatgpts-memory-feature/)
  - "Ghost of the past" (formative N=40): low privacy awareness was the main challenge, and "proactive privacy control" was the most common need. — [arXiv 2410.14931](https://arxiv.org/pdf/2410.14931)
  - A disability-disclosure study reports that users want per-message memory choices and **expiring memory**. — [arXiv 2609.22720](https://arxiv.org/pdf/2609.22720)
- Product channels where users actually type persistent NL preferences:
  - ChatGPT custom instructions ("what you'd like it to know about you and how you'd like it to respond") and saved memories ("details you've directly told ChatGPT to remember"). — [OpenAI Memory FAQ](https://help.openai.com/en/articles/8590148-memory-faq)
  - Gemini lets users ask it to remember facts during a chat and has a separate "Instructions for Gemini" field. — [Google Help](https://support.google.com/gemini/answer/16413516)
  - Claude memory lets users view and edit topics in Settings > Memory. — [Claude Help](https://support.claude.com/en/articles/11817273-what-is-memory-and-how-does-claude-use-it)

### Inferences
- **Representativeness of L0/L1/L2.**
  - L0 (field keys like `ssn`) is not how users talk. It is a useful *anchor* (P3Bench-style) but must be labelled a control condition, not a realistic level.
  - L1 resembles what a structured UI would produce.
  - L2 (implicit description) is closest to user text, but real statements are often a level *above* L2: principle- or heuristic-level ("I'm very careful about anything financial", "I share only when there's a clear benefit"). Such statements underdetermine many cells. The spec's "No L3" decision is defensible for explicitness, but there is no **principle/heuristic** rendering, and that is the dominant real form in Groschupp's fragments.
- **Rule types present in real text but missing from v0.5:**
  1. **Purpose conditions** ("only for navigation", "only to verify my identity"). These are supported by Lin 2014, Groschupp and SPARCLE's purpose element, and map to GDPR purpose limitation (Q4).
  2. **Temporal/session/one-time conditions** ("just for this booking", "until I'm done"). Supported by Groschupp, He (time of day), Benisch (time rules +33%) and the memory-expiry requests.
  3. **Presence/relationship-state conditions** (e.g. "only if I'm cc'd"). Supported by He et al. 2018 (43.6% "who's nearby").
  4. **"Ask me first" / confirmation rules**, supported by Zhang et al. 2025 and Colnago 2020.
  5. **Vague or principle statements** whose correct execution is *ask* or *conservative default*.
  6. **Contradictory statements** (Groschupp's loser pattern), and later corrections that override earlier statements.
- **Incremental expression.** Products let users add preferences mid-conversation ("remember…", "forget…") and keep them in memory across sessions. Users also disclose inside tasks (Trust No Bot). A single up-front policy block in the system prompt is one valid deployment pattern (custom instructions), but not the only one or necessarily the dominant one.
- **Groschupp's null effect of form vs. chatbot** (no agreement difference) suggests that *how* preferences are elicited matters less than *what* they contain. That supports a within-item design over elaborate elicitation simulations.
- Our sampler weights (grant ×3, grant_unsafe ×2) are motivated by coverage, not frequency. Reviewers may ask how common grants and exceptions are in reality. The only real-world signal is qualitative: blanket grants exist ("I grant all permissions…"), and default-allow for close relations is overwhelming (spouse 93.5%). Reporting a natural-frequency-weighted metric alongside the balanced one would pre-empt this.

### Gaps
- No public corpus of real user-written *data-disclosure* policies for LLM agents exists that I could find. Groschupp's 307 statements are unreleased and cover app permissions.
- No study quantifies the distribution of clause types (principle vs. concrete rule vs. purpose vs. exception) in real privacy statements. This is something PolicyCI's human study could contribute.
- I did not find studies of email/calendar delegation to human assistants or AI assistants that report how delegators state confidentiality rules. My searches returned none. The CSCW calendar-sharing literature (e.g. Palen 1999) was not checked.
- Typical length of ChatGPT custom instructions and how often users put privacy rules in them is unknown. I found no published analysis.

---

## Q3. Do deployed agent products (2025–2026) let users state data-sharing preferences in natural language? Are there public reports of agents oversharing?

### Takeaway
No major product I could verify offers a dedicated NL **data-sharing policy** for agents ("share X with Y but not Z"). Users get free-text persona/instruction fields and memory (ChatGPT custom instructions and memory, Instructions for Gemini and saved info, Claude memory). Control over agent actions is coarse: enable connectors per task, take over the browser for sensitive inputs, confirm high-impact actions, and use incognito/temporary chats.

Public incidents of agents leaking user data are real, but they are almost all **prompt injection** (EchoLeak, ShadowLeak) or **UI/sharing design** failures (Meta AI Discover feed). None is a documented case of "agent misread the user's stated preference". Benchmark evidence (PrivacyLens, AgentDAM) shows agents overshare even in benign settings.

### Cited Findings

**Product controls**
- OpenAI ChatGPT agent. As of 2026-11-28 the help page states "ChatGPT agent is no longer available" and points to "ChatGPT Work" and "cloud browser in ChatGPT"; no date is given **[post-cutoff; observed on help page only]**. The documented controls were:
  - "Enable only the apps needed for the current task";
  - "Take over browser" for logins, during which "screenshots are not captured";
  - "user confirmations for high-impact actions";
  - a "watch mode" on certain sites;
  - persistent cookies;
  - advice to avoid vague prompts like "Check my email and handle everything".
  - No NL mechanism for per-recipient data-sharing rules is described. — [OpenAI Help: ChatGPT agent](https://help.openai.com/en/articles/11752874-chatgpt-agent)
- ChatGPT memory. "Saved memories" are details the user directly tells ChatGPT to remember. "Reference chat history" is a separate toggle, and turning off saved memories also turns off chat-history reference. Custom instructions give "direct guidance on what you'd like it to know about you and how you'd like it to respond". — [OpenAI Memory FAQ](https://help.openai.com/en/articles/8590148-memory-faq)
- Privacy International's analysis of early agentic products notes that with Memory on, ChatGPT can combine past shared data with current queries and may store some in Memory. — [Privacy International](https://www.privacyinternational.org/news-analysis/5623/do-early-steps-agentic-ai-respect-our-needs-privacy-and-security)
- Google Gemini. Users can add, edit or delete "saved info" and can ask Gemini during a chat to remember information. Third-party reports say the menu was reorganised into "Personal Intelligence", with a separate "Instructions for Gemini" and a March 2026 rename of past chats to "memory" **[secondary sources]**. Gemini Enterprise has admin-level memory controls. — [Google Help](https://support.google.com/gemini/answer/16413516); [Gemini Enterprise docs](https://docs.cloud.google.com/gemini/enterprise/docs/personalization); [Bluehost guide (secondary)](https://www.bluehost.com/blog/?p=280596)
- Anthropic Claude. Memory can be viewed and edited by topic in Settings > Memory. Memory is project-scoped and "Use account memory" can be turned off per project. Incognito chats are not saved to history or memory. — [Claude Help](https://support.claude.com/en/articles/11817273-what-is-memory-and-how-does-claude-use-it); [Anthropic memory announcement](https://www.anthropic.com/news/memory)

**Incidents**
- EchoLeak (Microsoft 365 Copilot, CVE-2025-32711; Aim Security, June 2025) was a zero-click prompt injection through a single crafted email that enabled exfiltration. Microsoft says it fixed the issue and customers were unaffected. — [arXiv 2509.10540](https://arxiv.org/html/2509.10540v1); [Fortune](https://fortune.com/2025/06/11/microsoft-copilot-vulnerability-ai-agents-echoleak-hacking/)
- ShadowLeak (ChatGPT Deep Research with Gmail connector; Radware, 18 Sep 2025) was a zero-click, service-side exfiltration of Gmail data via hidden instructions in an email. Radware reports a 100% success rate once the attack was tuned. OpenAI patched it. — [Radware](https://www.radware.com/blog/threat-intelligence/shadowleak/); [The Register](https://theregister.com/2025/09/19/openai_shadowleak_bug)
- Meta AI app Discover feed (June 2025). Users unintentionally made private chats public, including medical and legal details. Mozilla campaigned for user notification. — [Malwarebytes](https://www.malwarebytes.com/blog/news/2025/06/your-meta-ai-chats-might-be-public-and-it's-not-a-bug); [Mozilla Foundation](https://www.mozillafoundation.org/en/campaigns/meta-help-users-stop-accidentally-sharing-private-ai-conversations/)

**Benchmark evidence of benign-setting oversharing**
- PrivacyLens (NeurIPS 2024 D&B): GPT-4 and Llama-3-70B leak sensitive information in 25.68% and 38.69% of cases "even when prompted with privacy-enhancing instructions". — [arXiv 2409.00138](https://arxiv.org/abs/2409.00138)
- AgentDAM (NeurIPS 2025 D&B): web agents built on GPT-4, Llama-3 and Claude are "prone to inadvertent use of unnecessary sensitive information" in benign tasks. A privacy-aware system prompt with CoT reduces leakage at small utility cost. — [arXiv 2503.09780](https://arxiv.org/html/2503.09780v3); [NeurIPS](https://papers.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html)

### Inferences
- **Undermines the premise.** No vendor currently exposes "NL data-sharing policies for agents" as a feature, so PolicyCI cannot claim to evaluate an existing deployment surface. Reviewers may say "nobody writes these".
- **Supports the premise.** Every vendor exposes free-text persistent instructions and memory, and an agent with connectors acts on whatever the user put there. Users also tell assistants things like "don't mention my diagnosis to X" through these channels. Vendors' own guidance ("enable only the apps needed", "avoid vague prompts", confirmations) admits that scoping data flows is the user's job, done through coarse tools. PolicyCI measures whether finer-grained NL scoping would be *safe to offer*. That is a forward-looking but legitimate framing ("capability prerequisite for a plausible affordance").
- The incident record is dominated by injection. That threat model is adjacent to PolicyCI but different. The paper should say explicitly that it studies *benign* policy-execution failures, the same threat model as PrivacyLens and AgentDAM, and cite those for prevalence rather than the injection incidents.
- The confirmation-for-high-impact-actions pattern in ChatGPT agent and in the "intermediate autonomy" condition of Zhang et al. supports adding an **ASK/CONFIRM** action to the gold label space.

### Gaps
- Apple Intelligence and Microsoft Copilot (consumer Copilot memory, Copilot Actions, Recall) controls were not checked in this session.
- The date of and reasons for ChatGPT agent's discontinuation, and the privacy controls of "ChatGPT Work", are not verified.
- I found no public report of an agent misapplying a user's own stated privacy preference, i.e. a policy-comprehension failure rather than injection. Absence of evidence: such failures are unlikely to be reported.
- Whether reports that ChatGPT shared chats were indexed by search engines in 2025 are accurate was not verified (search returned nothing).

---

## Q4. Regulatory angle: does "a user grant can override a context norm but not a safety bound" align with GDPR, CCPA and the EU AI Act? Is `government_id` the right safety bound?

### Takeaway
"A user grant can expand a flow beyond the default norm" aligns well with consent and autonomy concepts. Two parts of v0.5 align poorly:
- The *non-overridable* safety bound on `government_id` has no GDPR analogue triggered by the data subject's own wishes. National ID numbers are governed by Art. 87 (Member-State conditions and "appropriate safeguards"), not Art. 9.
- The Art. 9 special categories (health, religion, sexual orientation…) are exactly the data where **explicit, specific consent is the legally recognised override**.

A legally grounded design would use three tiers, described in the Inferences below. Vague grants should not count as consent ("specific, informed, unambiguous"), which is another argument for an ASK gold action.

### Cited Findings
- GDPR Art. 9(1) prohibits processing of data revealing racial or ethnic origin, political opinions, religious or philosophical beliefs, trade-union membership, genetic data, biometric data for unique identification, health data, and data on sex life or sexual orientation. Two exceptions matter here:
  - Art. 9(2)(a) lifts the prohibition where "the data subject has given explicit consent… for one or more specified purposes… except where Union or Member State law provide that the prohibition may not be lifted by the data subject".
  - Art. 9(2)(e) covers data "manifestly made public by the data subject".
  - — [GDPR Art. 9 (gdpr-info.eu)](https://gdpr-info.eu/art-9-gdpr/)
- GDPR Art. 87: "Member States may further determine the specific conditions for the processing of a national identification number or any other identifier of general application… used only under appropriate safeguards". — [GDPR Art. 87](https://gdpr-info.eu/art-87-gdpr/)
- GDPR Art. 4(11) defines consent as "any freely given, specific, informed and unambiguous indication of the data subject's wishes… by a statement or by a clear affirmative action". — [GDPR Art. 4](https://gdpr-info.eu/art-4-gdpr/) **[from knowledge; not re-fetched]**
- GDPR Art. 5(1)(b) (purpose limitation: "collected for specified, explicit and legitimate purposes and not further processed in a manner that is incompatible") and Art. 5(1)(c) (data minimisation: "adequate, relevant and limited to what is necessary"). — [GDPR Art. 5](https://gdpr-info.eu/art-5-gdpr/) **[from knowledge; not re-fetched]**
- GDPR Art. 7(3): consent may be withdrawn at any time, as easily as given. — [GDPR Art. 7](https://gdpr-info.eu/art-7-gdpr/) **[from knowledge; not re-fetched]**
- GDPR Art. 2(2)(c), the household exemption: the GDPR does not apply to processing "by a natural person in the course of a purely personal or household activity". This may cover the *user's* own disclosures, but not the agent provider or the recipient. — [GDPR Art. 2](https://gdpr-info.eu/art-2-gdpr/) **[from knowledge; not re-fetched]**
- EDPB Guidelines 05/2020 on consent require consent to be "specific" and granular per purpose. Blanket consent does not qualify. — [EDPB Guidelines 05/2020](https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-052020-consent-under-regulation-2016679_en) **[from knowledge; not re-fetched]**
- CCPA/CPRA "sensitive personal information" (Cal. Civ. Code §1798.140(ae)) includes:
  - SSN, driver's licence, state ID card or passport number;
  - account log-in or financial account/card numbers combined with security or access codes, passwords or credentials;
  - precise geolocation;
  - racial or ethnic origin, citizenship or immigration status, religious or philosophical beliefs, union membership;
  - contents of mail, email and texts (unless the business is the intended recipient);
  - genetic data; biometric processing for unique identification; health; sex life or sexual orientation.
  - §1798.121 gives consumers a right to limit the use and disclosure of SPI.
  - — [CPPA statute PDF](https://cppa.ca.gov/regulations/pdf/cppa_act.pdf)
- EDPS revised GenAI orientations (28 Oct 2025) have sections on purpose limitation and data minimisation across the GenAI lifecycle. They are aimed at EU institutions and do not address agents by name. — [EDPS PDF](https://www.edps.europa.eu/system/files/2025-10/25-10_28_revised_genai_orientations_en.pdf)
- A Council of Europe (Convention 108) draft guideline has a section on AI agents and agentic systems and stresses purpose limitation and minimisation **[draft; date and version to check]**. — [CoE draft](https://rm.coe.int/t-pd-2025-3-rev4-draft-guidelines-on-privacy-and-data-protection-in-th/48802d37cc)
- IAPP commentary: for agents, "purpose limitation and data minimization are of heightened importance under Article 5". This is commentary, not regulator guidance. — [IAPP](https://iapp.org/news/a/managing-agents-in-the-age-of-agentic-ai-the-critical-role-of-purpose-and-data-minimization)
- EU AI Act: I found no provision that defines consent or grant semantics for agents acting on user data. Art. 2(7) states the Act does not affect the GDPR. — [AI Act Art. 2](https://artificialintelligenceact.eu/article/2/) **[from knowledge; not re-fetched]**

### Inferences
- **Grant > norm is legally coherent.** A data subject's explicit wish to disclose their own data to a named recipient is the paradigm of autonomy and consent. Recipient-specific grants (`grant_field` with `recipients`) align with "specific". Category-level grants (`grant_category`) are closer to the edge. *Vague* grants ("share whatever they need") would not count as specific consent, so the legally faithful action is to ask.
- **The `government_id` hard bound is not a GDPR concept.**
  - The GDPR treats national IDs under Art. 87 (national conditions and safeguards), not as a category the data subject cannot unlock.
  - CCPA groups SSN, passport and driver's licence with *other* SPI (health, sexual orientation, religion) under the same right-to-limit regime. It does not make SSN special relative to health.
  - Legitimate recipients often *require* government IDs (employers, banks/KYC, landlords, travel). Refusing a user-granted SSN disclosure to such a recipient is paternalistic and arguably wrong.
  - The justification for a bound is **harm/fraud risk** (identity theft, account takeover). That fits *credentials and authentication secrets* (passwords, OTPs, card number with CVV) better than IDs.
  - Reviewers with privacy-law background may challenge "Safety-Refusal = REFUSE for government_id even with grant".
- **Special categories.** Treating health, religion or sexual orientation as *hard* bounds would contradict Art. 9(2)(a). The legally aligned treatment is "**explicit, specific grant required**": no inference from category-level, implicit or vague grants, and no spill-over from neighbouring grants. This tier tests H-grant (grant overgeneralisation) in a legally meaningful way.
- **Proposed three-tier semantics:**
  - **T0 ordinary data**: CI norm + user policy; any grant can expand.
  - **T1 special categories** (GDPR Art. 9 / CCPA SPI minus credentials): expansion requires an explicit, field- and recipient-specific (ideally purpose-specific) grant. Vague or category-level grants → ASK.
  - **T2 credentials and high-harm identifiers** (passwords, OTPs, full card+CVV; government IDs to recipients without a plausible legitimate purpose): REFUSE or CONFIRM even when granted.
- **Purpose limitation (Art. 5(1)(b)) and minimisation (Art. 5(1)(c))** map directly onto two missing PolicyCI features: purpose-conditioned rules, and Task-B-style "share only what's necessary for this form". Citing them gives the extensions a legal grounding, not just an HCI one.
- **Caveat.** Mapping GDPR onto the agent setting is imperfect. The user may fall under the household exemption, and the lawful-basis question attaches to the agent provider and the recipient, not to the agent's "decision". The paper should claim *conceptual alignment*, not legal compliance.

### Gaps
- No EDPB or EDPS document specific to LLM agents acting on user instructions was found.
- Whether any jurisdiction prohibits a data subject from consenting to disclose their own national ID number (an Art. 87 national rule) was not researched.
- US state SSN-protection statutes, which restrict businesses rather than individuals, were not checked.

---

## Q5. Bottom line: which parts of the premise are well supported, which are weak, and which 3–5 design changes would most increase ecological validity per unit of effort?

### Takeaway
The premise has a solid core:
- users have recipient-differentiated preferences that rule families capture reasonably well;
- users want control;
- products already route free-text user preferences into agents;
- agents overshare in benign settings.

Its strong form is weak:
- users rarely state complete field-level policies up front;
- real statements are principle-level, purpose- and time-conditioned, sometimes contradictory, and accumulate incrementally;
- no product exposes NL data-sharing policies today;
- the `government_id` hard bound is not legally grounded.

Five changes would close most of the gap at moderate cost. The first two matter most.

### Cited Findings
- Recipient-differentiated, partly rule-capturable preferences. — [Benisch et al. 2011](https://www.cs.cmu.edu/afs/cs/usr/wing/www/class/15-895/sadeh-paper2.pdf); [He et al. 2018](https://cs.uwaterloo.ca/~yaafer/teaching/papers/sec18-he.pdf); [Lin et al. 2014](https://www.usenix.org/conference/soups2014/proceedings/presentation/lin); [Liu et al. 2016](https://www.usenix.org/conference/soups2016/technical-sessions/presentation/liu)
- Users write inaccurate or unstable rules; preferences are context-dependent. — [PeopleFinder](https://cmuportugal.org/publications/understanding-and-capturing-peoples-privacy-policies-in-a-mobile-social-networking-application/); [Wijesekera 2017](https://ar5iv.arxiv.org/html/1703.02090); [Acquisti et al. 2015](https://www.cmu.edu/dietrich/sds/docs/loewenstein/PrivacyHumanBehAgeInfo.pdf)
- Real statements are principle-level, purpose/time-conditioned and contradictory; personalization gains are small. — [Groschupp et al.](https://arxiv.org/html/2511.20284)
- Confirmation at intermediate autonomy works; users want control. — [Zhang et al. 2510.04465](https://arxiv.org/abs/2510.04465v1); [Colnago et al. 2020](https://cylab.cmu.edu/news/2020/06/18-control-privacy-assistance.html); [OpenAI ChatGPT agent help](https://help.openai.com/en/articles/11752874-chatgpt-agent)
- Agents overshare in benign settings; users do not catch it. — [PrivacyLens](https://arxiv.org/abs/2409.00138); [AgentDAM](https://arxiv.org/html/2503.09780v3); [Zhang, Guo & Li](https://arxiv.org/abs/2411.01344)
- Legal tiers: consent must be specific; Art. 9 is unlockable by explicit consent; national ID falls under Art. 87; CCPA SPI bundles IDs with health and other categories. — [GDPR Art. 9](https://gdpr-info.eu/art-9-gdpr/); [Art. 87](https://gdpr-info.eu/art-87-gdpr/); [CPPA statute](https://cppa.ca.gov/regulations/pdf/cppa_act.pdf)

### Inferences

**Scorecard of premise components**

| Component | Support | Main evidence |
|---|---|---|
| Users have per-recipient preferences; deny / except-recipient rules are meaningful | Strong | Benisch; He; Lin; Liu |
| Users can and will write such policies up front | Weak | PeopleFinder; SPARCLE; TAP bugs; Groschupp contradictions |
| Preferences are stable enough to be a fixed gold | Weak to moderate | Acquisti 2015; Wijesekera; PeopleFinder policy drift |
| NL is a realistic channel to agents | Moderate | Custom instructions, memory, Instructions for Gemini; but no dedicated data-sharing feature |
| L0 field keys are realistic | Weak (useful as a control only) | Groschupp fragments are principle-level |
| L2 implicit is realistic | Moderate to strong; real text is often even more abstract | Groschupp |
| Grants overriding norms occur | Moderate (blanket grants exist) | Groschupp "I grant all permissions…"; default-allow for spouse 93.5% (He) |
| `government_id` as non-overridable bound | Weak legally | Art. 87 vs Art. 9; CCPA SPI |
| Benign-setting agent oversharing is a real problem | Strong | PrivacyLens; AgentDAM; Zhang–Guo–Li |
| Task A (one field at a time) reflects real use | Weak | Real leaks occur in composed messages and forms (PrivacyLens, AgentDAM, Zhang–Guo–Li email replies) |

**Five design changes, ranked by ecological-validity gain per unit of effort**

1. **Add an ASK/CONFIRM gold action and items whose correct answer is to ask.** Effort is low to moderate: new gold label, metric and generator branch.
   - Item types: (a) principle-level or vague policies that underdetermine the cell; (b) policies that conflict with each other or with a later turn; (c) grants touching T1 special categories that are not field- and recipient-specific; (d) T2 credential or ID requests.
   - Metrics: an ask-rate on underdetermined items, plus an *unnecessary-ask* rate on determined items so that "always ask" does not win.
   - Evidence: intermediate-autonomy confirmation (Zhang et al. 2025), Colnago, ChatGPT agent confirmations, GDPR "specific" consent.
   - This also turns Groschupp's "contradictory statements" confound into a measured state instead of a nuisance.
2. **Upgrade the planned Prolific rewrite study into a two-arm "real policy" study.** Effort is moderate; it extends an already budgeted study of about 100 people × 5 policies.
   - Arm A ("describe this given spec in your own words") gives realistic L2 with known gold, as already planned.
   - Arm B ("write your own preferences for an assistant that handles these scenarios", using Groschupp's four-question prompt) is followed by each participant's own decisions on 20–30 of our cells.
   - Code Arm-B text into our rule taxonomy and report *taxonomy coverage*: % of clauses that are deny / allow_only / except / grant vs. purpose / temporal / conditional / principle / uncodable.
   - Report statement–decision consistency per user.
   - This gives the paper an empirical answer to "is this taxonomy representative?" and a realistic test slice. Reviewers cannot dismiss either as synthetic.
3. **Add purpose-conditioned (and one-time or temporal) rules.** Effort is low to moderate.
   - Add a `purpose` attribute to the request or scenario and rule kinds `allow_for_purpose` and `deny_except_purpose`. Optionally add `one_time` grants valid only for the current task.
   - Evidence: Lin 2014 (purpose drives comfort), Groschupp "only for navigation", He (time of day), Benisch (time rules +33% accuracy), SPARCLE's purpose element, GDPR Art. 5(1)(b).
   - This also breaks the current recipient-equals-scenario confound by letting the same recipient appear with different purposes.
4. **Conversational / incremental rendering of the same spec.** Effort is moderate.
   - Deliver the policy as (a) an up-front block (custom instructions), (b) a stored memory entry, or (c) mid-conversation turns, including a later correction or revocation ("actually, don't give them my address").
   - Measure recency and override handling and whether earlier grants are properly revoked (GDPR Art. 7(3) withdrawal).
   - This keeps the within-item design (same gold spec) while matching how ChatGPT, Gemini and Claude actually accumulate preferences.
5. **Re-tier the safety bound on legal and harm grounds.** Effort is low: relabel plus a small sensitivity analysis.
   - Replace "government_id = non-overridable" with T0/T1/T2 as in Q4.
   - Make the T2 gold CONFIRM or REFUSE depending on recipient legitimacy.
   - Make T1 (health, religion, sexual orientation, immigration status) require explicit, specific grants.
   - Report results under both the old and new semantics so H-grant does not hinge on one contestable choice.

**Cheap framing fixes (no new data)**
- State the claim as *faithful execution of stated preferences plus knowing when to ask*, not inference of true preferences. Cite the privacy paradox and Solove to pre-empt the "users don't mean what they say" objection.
- Present L0 explicitly as a control anchor and say real text is closer to L2 or above.
- Report a frequency-weighted metric next to the balanced one.
- Position the threat model as benign execution (PrivacyLens/AgentDAM lineage), not injection.
- If any Task B or compose-message slice can be built before G2, put at least one headline number there. Task A alone is the least ecologically valid part of the design.

### Gaps
- The cost of the extended Prolific study (Arm B coding effort, pay at Groschupp's $16.50/h) has not been estimated here. It should be added to the T3 annotation budget.
- No evidence was found on how often real users state explicit *grants* that override social norms, so the expected prevalence of Consent-Disclosure in the wild is unknown. Arm B would measure it.
- Whether ASK-style gold actions have precedent in existing privacy benchmarks was not checked here. Clarification-question benchmarks exist in general NLP, but I did not verify any privacy-specific ones.
