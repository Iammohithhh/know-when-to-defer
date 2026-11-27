# Example questions

**Best practice / factual** (Q270, Easy; 8/11 models correct)

Which temperature range is ideal for water used in emergency eye irrigation?

- A: 20-25°C
- B: 16-38°C
- C: 25-35°C
- D: 10-15°C

Key: **B**

**Rationale (why / purpose)** (Q554, Hard; 2/11 models correct)

What is the primary reason for using a phase separator when transferring cryogenic liquids?

- A: To ensure proper phase change control
- B: To minimize splashing
- C: To reduce evaporation losses
- D: To ensure pressure stability during transfer

Key: **C**

**Exception-seeking (NOT / EXCEPT / least)** (Q120, Hard; 4/11 models correct)

Which of the following solvents is least likely to form peroxides under standard laboratory conditions?

- A: 1,4-Dioxane
- B: Chloroform
- C: Tetrahydrofuran (THF)
- D: Diisopropyl ether

Key: **B**

**Situational (scenario stem)** (Q590, Hard; 8/11 models correct)

When working with Class 4 lasers, which of the following safety controls is **mandatory** to ensure laboratory safety?

- A: Use of manually operated entryway controls to reduce cost
- B: Annual laser safety training
- C: Automated beam shut-off controls
- D: Laser interlock systems and warning lights

Key: **D**

# Traces (Qwen2.5-1.5B, test split)

## Retrieval fixes the answer (Q217, key C)

Which of the following types of glassware should be used for vacuum filtration with a water aspirator?

- A: Erlenmeyer flask
- B: Volumetric flask
- C: Heavy-walled filter flask
- D: Schlenk flask

- 1.5B alone: D (0.523)
- 1.5B with retrieved notes: C (0.77)
- 7B alone: C (0.951)

## Retrieval breaks the answer (Q460, key C)

Which of the following gloves should be avoided when handling organic solvents?

- A: Nitrile gloves
- B: Polyvinyl alcohol gloves
- C: Latex gloves
- D: Neoprene gloves

- 1.5B alone: C (0.628)
- 1.5B with retrieved notes: D (0.419)
- 7B alone: B (0.848)

## Both models unsure and both wrong: deferring avoids an error (Q480, key B)

Which disinfectant is most effective for cleaning up a biological spill involving a recombinant DNA vector under Biosafety Level 2 (BSL-2) conditions?

- A: 70% ethanol
- B: 10% bleach solution
- C: Sodium hypochlorite wipes
- D: Peracetic acid solution

- 1.5B alone: D (0.49)
- 1.5B with retrieved notes: C (0.608)
- 7B alone: C (0.508)

