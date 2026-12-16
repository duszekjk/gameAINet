# GameAINet educational content handoff

## Scope
GameAINet is a university AI teaching and experimentation application. The macOS 26 SwiftUI educational infrastructure is in Sources/GameAINet/EducationView.swift. Preserve existing controls, bindings, training algorithms and keyboard shortcuts. Lessons must be offline and must not mutate actual experiment settings.

## Infrastructure
EducationTopic.all is the stable topic registry. EducationInfoButton(topic:) opens a native sheet; EducationLabel(title:topic:) combines a label and button. EducationLibrary is searchable from the sidebar, even without a project. EducationSheet dispatches by topic ID. Unknown or unregistered topics retain an explicit placeholder. The two original lessons have dedicated views and 46 lessons share a data-driven view from EducationLessons.swift; the ready state reflects authored content, not completion of manual academic review. Use native Swift Charts and SwiftUI Canvas or Shapes for diagrams. For complex equations, implement an offline accessible math renderer; the initial examples use Unicode notation, not a full LaTeX renderer.

## Completed lesson coverage

All 48 IDs in `EducationTopic.all` now have a lesson entry:
- Learning rate and MSE retain their dedicated native Swift Charts interactive examples.
- The other 46 topics have authored definitions, equations or formal notation, symbol explanations, worked examples, tradeoffs, GameAINet-specific explanations, external reference links and related-topic navigation in `EducationLessons.swift`.
- Interactive, explicitly synthetic charts demonstrate confusion matrices and thresholds, binary/categorical loss, train/validation curves, detection-box overlap, batch size, gradient accumulation, dropout, GRU state retention, TBPTT, latency/FPS, image resolution, caching, class balancing, initialization and MLP parameter counts. Including the two original lessons, there are 17 distinct experiments; related topics can share an experiment.
- Existing app-specific implementation notes are preserved as additional context rather than treated as the entire lesson.
- Every lesson works offline except for optional Further Reading links.
- The two textbook citations now have clickable official destinations: Goodfellow's authorized online text and MIT Press sales page; Bishop's Springer sales page. Papers and documentation link directly to their authorized online pages or PDF.

The 46 new entries cover driving-keys, driving-assistance, capture-source, recorded-controls, quality, tbptt, prefetch, epochs, batch-size, gradient-accumulation, dropout, augmentation, initialization, encoder, fusion, gru, advanced, simple, mlp, detector, confidence, balancing, keyboard-classes, checkpoint, loss, gap, standardized-evaluation, f1, precision, recall, accuracy, balanced-accuracy, frequency-mae, latency, fps, ocr, cache, future, threshold, distribution, preprocessing, resolution, segmentation, iou, bce and ce.

## Coverage verification

A registry-versus-lesson key comparison on the current branch found 48 registered topics and 48 lesson destinations (46 data-driven plus the two existing interactive lessons), with zero missing topic IDs.

**Important:** This verifies content registration, not native compilation or in-app visual behavior. macOS 26/Xcode testing, real VoiceOver navigation and independent academic review remain outstanding. Model-specific details should be checked against the active training version whenever its implementation changes.

## Required lesson structure
1. Formal definition and intuitive explanation.
2. Mathematical formulation with every symbol, units, assumptions and reduction convention defined.
3. At least one meaningful diagram, plot, worked example or interactive simulation where appropriate. Label synthetic data explicitly. Use actual model topology for implementation-specific diagrams.
4. Explain parameter tradeoffs, failure cases and limitations.
5. Explain the actual GameAINet implementation after inspecting relevant Swift and Python code; do not infer objective, optimizer, tensor shapes or metric aggregation from labels.
6. Cite authoritative papers or textbooks with authors, title, year and chapter/DOI/URL where available.
7. Add related topic links and accessible descriptions for visualizations. Support light/dark mode and keyboard navigation.

## Placement inventory
Initial contextual entry points are in TrainingView (advanced architecture, optimization, dropout, augmentation, learning rate, future-frame preview, loss/MSE and latency), MLPTrainingView (duration, classifier, balancing, keyboard classes, detector, dense network, checkpoint and learning rate), PlayView (OCR, inference FPS, prediction confidence), and App experiment dashboard (loss, gap, accuracy). Some buttons are inside expandable groups. The searchable library exposes all registered topics.
Remaining placement work: add inline buttons to each individual parameter, metric card and chart; recording resolution/FPS and capture controls; benchmark detector/latency/FPS; architecture viewer and each architecture; all universal metric cards. Inspect actual labels and bindings before inserting. Do not put interactive buttons inside other buttons or picker options. Do not hide primary controls behind help sheets.

## Evaluation cautions
Architecture-specific losses must not be used for cross-model rankings. Universal evaluation metrics are pending implementation; teach definitions but clearly label unavailable measurements. For multilabel keyboard states specify macro/micro averaging, threshold policy, absent classes and zero-denominator conventions. Compare on identical frozen validation frames. Distinguish throughput from latency and predicted actions from executed actions.

## Acceptance checklist
Build with macOS 26 SDK; open every contextual sheet and library topic; verify all placeholder statuses; verify equations and examples against references; check plots, resizing, VoiceOver, keyboard navigation and dark mode; confirm no training settings or behavior change when opening lessons. No native build or visual validation has yet been performed for this branch.
