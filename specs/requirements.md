# Requirements

**Product:** Knobs, a playground where anyone can learn how AI works by turning its knobs.

**Customer:** a curious person with a browser. They may know no maths, or may be an ML engineer who wants to *see* something they already use.

**Customer problem:** AI explanations are either hand-wavy or walls of equations. Neither lets you change something and watch what happens.

## Tenets (unless you know better ones)
1. **It is real.** Models train live in the page. We never play back a fake animation as if it were computation. Simulations are labelled as simulations.
2. **Touch before text.** Something moves within five seconds of opening a lab.
3. **One idea per lab.** Depth is opt-in.
4. **Free forever.** Static files. No server, key, account, tracking or build step.

## User stories and acceptance criteria (EARS)

### R1 Learn by manipulating
- R1.1 WHEN a learner opens a lab THE SYSTEM SHALL show a working, already-interesting state without any input.
- R1.2 WHEN a learner moves a control THE SYSTEM SHALL update the visual within 100 ms, or show training progress live.
- R1.3 WHEN a learner presses Reset THE SYSTEM SHALL restore the lab's defaults.

### R2 Watch performance
- R2.1 WHILE a model is training THE SYSTEM SHALL plot loss, and accuracy where it is meaningful, in real time.
- R2.2 WHILE a model is training THE SYSTEM SHALL keep the page responsive by working in slices of at most 12 ms a frame.
- R2.3 IF a loss becomes non-finite THEN THE SYSTEM SHALL stop, say that training diverged and suggest a fix.

### R3 Go deep
- R3.1 THE SYSTEM SHALL explain each lab at three depths: Intuition, Mechanics, Maths, and give equivalent PyTorch-style code.
- R3.2 Each lab SHALL offer at least three experiments that are ticked off automatically when the learner achieves them.

### R4 Share and resume
- R4.1 WHEN a control changes THE SYSTEM SHALL store its value in the URL so that a link reproduces the setup.
- R4.2 THE SYSTEM SHALL remember completed experiments on the device only.

### R5 Work for everyone
- R5.1 THE SYSTEM SHALL work from 360 px wide upward without horizontal page scroll.
- R5.2 Every control SHALL be keyboard operable and labelled; colour SHALL never be the only signal.
- R5.3 WHERE the learner prefers reduced motion THE SYSTEM SHALL not autoplay decorative motion.
- R5.4 THE SYSTEM SHALL support light and dark themes.

### R6 Correct
- R6.1 Every differentiable operation SHALL pass a numerical gradient check in CI.
- R6.2 Every lab SHALL mount, respond to all its controls and unmount without errors in an automated test.
- R6.3 Every training lab SHALL have a test showing that its model learns.
