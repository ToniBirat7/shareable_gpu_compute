---
type: concept
title: "Client-Side Activation Cache"
tags: [prior-art, fault-tolerance]
---

# Client-Side Activation Cache

Petals pattern: cache hidden state at each pipeline boundary.
On node failure at stage K: resume from cached stage K-1 state.
Zero overhead on happy path. Adopt in dispatcher.py.
