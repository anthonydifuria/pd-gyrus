# Gyrus Roadmap

This document tracks the development of the Gyrus project.

**Legenda status:**
- ⬜ Todo
- 🔄 In Progress
- ✅ Done

---

## v0.1.0 — Initial Convolution

**Obiettivo:** Primo external funzionante con convoluzione base in tempo reale.

### Setup e infrastruttura
- ✅ Configurare CMake base
- ✅ Setup GitHub Actions CI (build Linux + macOS + Windows) - suspended for now, parked in `delete/`
- ✅ Integrare framework di testing (Catch2)
- ✅ Configurare linting e formattazione codice (clang-format)
- ✅ Creare template per issue e pull request
- ✅ Creare cartella `docs/` con documentazione tecnica
- ✅ Aggiornare `ARCHITECTURE.md` con struttura completa
- ✅ Creare script `scripts/build_and_test.sh` per build locale
- ✅ Verificare compilazione locale su Linux
- ✅ Default Release build type and statically linked KissFFT (the external no longer needs a separate shared library)

### DSP Core
- ✅ Definire interfacce base (FFT)
- ✅ Integrare KissFFT via FetchContent (mborgerding/kissfft)
- ✅ Implementare KissFFTWrapper
- ✅ Implementare PartitionStrategy interface
- ✅ Implementare PartitionPlan
- ✅ Implementare PartitionConfig
- ✅ Implementare UniformPartitioning
- ✅ Implementare ConvolutionEngine base (Overlap-Add)
- ✅ Frequency-domain delay line: one forward and one inverse FFT per block, no allocation in `process()`
- ✅ Support any block size, not only powers of two
- ⬜ Implementare Kernel Manager e Buffer Manager

### Pure Data External
- ✅ Creare struttura cartella e CMake per external
- ✅ Scaricare header Pure Data via FetchContent
- ✅ Implementare external base `gyrus.conv~` (passthrough audio)
- ✅ Integrare ConvolutionEngine nell'external (built-in reverb-like kernel of 1 s; the engine follows the Pd block size and sample rate)
- ✅ Kernel from a WAV file (Fixed Mode): a bang opens a file dialog, the first channel is read and resampled; the built-in kernel is used until a file is chosen
- ✅ Live kernel, rolling window (message `stream`, kernel signal at the second inlet, `LiveKernelConvolutionEngine`); accumulation and block update modes are still to do

### Test DSP
- ✅ Test Version string
- ✅ Test FFT identity (forward + inverse = original)
- ✅ Test PartitionPlan validation
- ✅ Test UniformPartitioning
- ✅ Test identità (convoluzione con impulso)
- ✅ Test ritardo (convoluzione con delay)
- ✅ Test precisione numerica (engine vs direct convolution, many kernel and block sizes)
- ✅ Test caricamento kernel da file (WAV reader and resampler tests)
- ✅ Test live kernel engine (against a direct computation; checked in Pd 0.54 against numpy)

### Documentazione
- ⬜ README.md completo (installazione, uso base)
- ⬜ BUILDING.md (istruzioni compilazione)
- ✅ ARCHITECTURE.md (panoramica architettura)
- ⬜ Help patch `gyrus.conv~-help.pd`

### Criteri di completamento
- [ ] `gyrus.conv~` compila senza errori su Linux e macOS
- [ ] Convoluzione in tempo reale funziona correttamente
- [ ] Tutti i test DSP passano
- [ ] CI verde su ogni push (the automatic CI is suspended for now: workflow parked in `delete/`)
- [ ] Documentazione base completa

---

## v0.2.0 — Advanced Convolution

**Obiettivo:** Strategie di partizionamento avanzate e manipolazione kernel.

### DSP Core
- ⬜ Implementare ProgressivePartitioning
- ⬜ Implementare RegressivePartitioning (sperimentale)
- ⬜ Implementare kernel replacement con crossfade
- ⬜ Ottimizzare gestione memoria per kernel lunghi (30-60s)

### Kernel Manipulation
- ⬜ Position control
- ⬜ Playback speed (varispeed)
- ⬜ Reverse playback
- ⬜ Loop mode
- ⬜ Start/End point

### Integrazione Pure Data
- ⬜ Esporre messaggi per kernel manipulation
- ⬜ Implementare sostituzione kernel in tempo reale
- ⬜ Testare stabilità con kernel switching frequente

### Test DSP
- ⬜ Test strategie di partizionamento (confronto risultati)
- ⬜ Test kernel replacement continuity
- ⬜ Test long kernel processing
- ⬜ Benchmark CPU (confronto strategie)

### Documentazione
- ⬜ ALGORITHMS.md (descrizione strategie partizionamento)
- ⬜ Esempi Pure Data avanzati
- ⬜ Performance guide

### Criteri di completamento
- [ ] Almeno 2 strategie di partizionamento funzionanti
- [ ] Kernel manipulation base operativa
- [ ] Benchmark documentati
- [ ] Nessun crash con kernel switching

---

## v0.3.0 — Deconvolution

**Obiettivo:** Primo external di deconvoluzione.

### DSP Core
- ⬜ Implementare DeconvolutionEngine
- ⬜ Implementare Regularized Inverse (formula base)
- ⬜ Implementare offline deconvolution
- ⬜ Implementare real-time estimation (continuous)
- ⬜ Implementare capture and solve mode

### Integrazione Pure Data
- ⬜ Creare external `gyrus.deconv~`
- ⬜ Implementare due ingressi (reference + response)
- ⬜ Implementare messaggi (solve, clear, lambda)

### Test DSP
- ⬜ Test deconvolution accuracy
- ⬜ Test regularized inverse
- ⬜ Test offline vs real-time comparison
- ⬜ Test stabilità numerica

### Documentazione
- ⬜ Help patch `gyrus.deconv~-help.pd`
- ⬜ Esempi di utilizzo
- ⬜ Documentazione parametri regolarizzazione

### Criteri di completamento
- [ ] `gyrus.deconv~` compila e funziona
- [ ] Deconvoluzione offline produce risultati corretti
- [ ] Real-time estimation stabile
- [ ] Test accuracy superati

---

## v0.4.0 — Experimental Architecture

**Obiettivo:** Piattaforma estensibile per contributi della comunità.

### DSP Core
- ⬜ Implementare AdaptivePartitioning
- ⬜ Implementare RandomPartitioning (con seed)
- ⬜ Implementare HybridPartitioning
- ⬜ Raffinare interfaccia PartitionStrategy
- ⬜ Implementare kernel modulation (LFO, envelope)

### Integrazione Pure Data
- ⬜ Esporre parametri adaptive partitioning
- ⬜ Implementare kernel modulation controls

### Community
- ⬜ CONTRIBUTING.md completo
- ⬜ Documentazione per nuovi algoritmi
- ⬜ Template per submission algoritmi
- ⬜ Code review guidelines

### Test DSP
- ⬜ Test strategie sperimentali
- ⬜ Regression test suite completa
- ⬜ Performance benchmarks comparativi

### Criteri di completamento
- [ ] Interfaccia PartitionStrategy stabile e documentata
- [ ] Almeno un contributo esterno integrato
- [ ] Suite test completa e automatizzata

---

## v1.0.0 — Stable Release

**Obiettivo:** Release stabile con supporto completo.

### Stabilizzazione
- ⬜ Code review completo
- ⬜ Ottimizzazioni performance
- ⬜ Gestione errori robusta
- ⬜ Memory leak testing

### Compatibilità
- ⬜ Test estensivi Pure Data (varie versioni)
- ⬜ Test compatibilità PlugData
- ⬜ Test su diverse piattaforme (Apple Silicon, Intel, Windows)

### Distribuzione
- ⬜ Setup GitHub Actions release workflow
- ⬜ Packaging automatici per piattaforma
- ⬜ Release notes automatiche
- ⬜ Prima release pubblica su GitHub

### Documentazione finale
- ⬜ Documentazione API completa
- ⬜ Tutorial e guide avanzate
- ⬜ THIRD_PARTY_LICENSES.md aggiornato
- ⬜ CHANGELOG.md

### Criteri di completamento
- [ ] Zero crash in test prolungati
- [ ] Documentazione completa
- [ ] Release pubblica disponibile
- [ ] CI/CD fully automated

---

## Task trasversali (continui)

### Manutenzione
- ⬜ Aggiornare dipendenze esterne
- ⬜ Monitorare performance regression
- ⬜ Gestire issue e pull request
- ⬜ Aggiornare documentazione

### Community
- ⬜ Rispondere a domande
- ⬜ Review contributi esterni
- ⬜ Partecipare a forum Pure Data
- ⬜ Presentare il progetto (conferenze, workshop)

---

## Note

- Le date non sono fisse, lo sviluppo procede per milestone
- Ogni milestone può essere suddiviso in sotto-task più piccoli
- I task possono essere riordinati in base alle priorità
- I contributi della comunità possono accelerare alcune milestone