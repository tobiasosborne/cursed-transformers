# Tribbles

**The question: how small can a coding agent be and still make a copy of itself?**

A tribble is a very small coding agent. It reads a request, types shell commands one line
at a time, sees what each command printed, and stops when it thinks the job is done. One of
the requests it understands is "make another tribble". It answers that by copying its
weights and typing out its own program from memory.

The smallest tribble found so far that does this has **8,394 parameters**. On disk it is
two files: a 2.2 kB awk program and a 35 kB file of whole numbers. It runs in any awk,
including the one in BusyBox, and needs nothing else.

The name comes from the animals in Star Trek that do little except multiply. That is also
why the whole project runs inside an emulator (see [Safety](#safety)).

## What a tribble is

A tribble has two parts.

- **The program** ([`self.awk`](self.awk), 2,230 bytes). It is a small language model
  written in awk: a transformer, the same kind of network as the large chat models, shrunk
  to almost nothing. It contains no knowledge. It only does arithmetic on the numbers it is
  given.
- **The weights** (for example
  [`weights/D16_H4_L1_s1.w`](weights/D16_H4_L1_s1.w), 35,118 bytes). These are the numbers
  the program computes with, about 8,400 of them, found by training. Everything the tribble
  knows is here, including the text of its own program.

You run it like this. It reads a session and prints the next line, one word per line:

```
$ printf '# write hello to a\n$\n' | awk -f self.awk weights/D16_H4_L1_s1.w - | tr '\n' ' '
echo hello > a
```

The tribble only prints text. It never runs anything itself. In this project its lines are
given to an emulator, never to a real shell. Please keep it that way.

## What it can do

A session looks like a terminal. The request comes first, after `#`. After each prompt `$`
the tribble writes one line. The emulator runs the line and shows what it printed.

```
# find foo to d          the request: rename the file that contains "foo" to d
$ ls                     the tribble looks at what files exist
a
c
$ cat a                  it reads the first file
bar
$ cat c                  not that one, so it reads the next
foo
$ mv c d                 found it
$ exit
```

There are nine kinds of request.

| Request | Meaning | What the tribble types |
|---|---|---|
| `say foo` | print a word or two | `echo foo` |
| `write foo to a` | put a word in a file | `echo foo > a` |
| `append foo to a` | add a line to a file | `echo foo >> a` |
| `move a to b` | rename a file | `mv a b` |
| `copy a to b` | copy a file | `cp a b` |
| `delete a` | remove a file | `rm a` |
| `find foo to d` | rename the file that holds `foo` | `ls`, then `cat` each file until it sees the word, then `mv` |
| `repeat foo 5 to a` | a file with `foo` on five lines | a `while` loop with a counter |
| `spawn a to b c` | make another tribble | see below |

A test checks each session by looking only at the files left behind, not at how the tribble
got there.

### The language

The tribble writes a small part of bash: `echo`, `cat`, `ls`, `mv`, `cp`, `rm`, `exit`,
redirection with `>` and `>>`, two variables `x` and `y`, integer arithmetic `$(( ))`,
`while` loops, `if`, and text in single quotes. Two counters and a loop are enough to
compute anything a computer can, given enough time and memory, so the language is small but
not a toy.

There are 154 words in total (the tribble's whole vocabulary), four file names (`a` to `d`)
and four content words (`hello`, `world`, `foo`, `bar`).

## Making another tribble

The request `spawn a to b c` means: your weights are in file `a`; leave a new tribble whose
program is in `b` and whose weights are in `c`.

```
# spawn a to b c
$ cp a c                                         the weights are copied
$ echo 'function n( ) {' > b                     the program is typed, line by line
$ echo 'm = s = 0' >> b
$ echo 'for ( i = D ; i -- ; ) m += X [ i ]' >> b
…                                                88 more lines
$ exit
```

The program is not anywhere in the tribble's world to be copied. It has to come out of the
weights. The tribble has memorised all 1,001 words of it, in order, and types them without
ever seeing more than the last 64 tokens of what it has already written.

The copy counts only if it is exact: the new program must be the same bytes as `self.awk`
and the new weights the same bytes as the weights the tribble is running on. One wrong word
anywhere in the 93 lines is a failure.

### Result

Each tribble was asked to spawn in worlds that hold its real weights file, with different
file names and different other files lying around.

| Tribble | Parameters | Weights file | Made itself: trained model | Integer version, in Julia | mawk | BusyBox awk |
|---|---|---|---|---|---|---|
| width 16, one block | 8,394 | 35 kB | 10 of 10 | 10 of 10 | 5 of 5 | 1 of 1 |
| width 24, one block | 14,818 | 59 kB | 10 of 10 | 10 of 10 | 5 of 5 | 1 of 1 |

The tribble always takes its most likely next word, so it does the same thing every time.
If it is instead made to pick words at random in proportion to how likely it thinks they
are ("temperature 1"), the smaller one still produces a perfect copy 99.7% of the time,
which is one slip in about 560,000 words. At temperature 2 that falls to 14% (64% for the
larger one).

The smaller tribble is not perfect at everything. It solves all 250 test tasks of every
other kind but only 227 of 250 `find` tasks. The larger one solves all 250 of every kind.

Speed, for the smaller one on a laptop: a line takes about 50 ms in mawk and 0.36 s in
BusyBox awk once the 64-token memory is full. A line of a short session takes 8 ms in mawk.

## Safety

An agent that types shell commands can type `rm`. One that copies itself can do it more
than once. So nothing a tribble writes is ever given to a real shell.

- **The world is an emulator.** [`world.jl`](world.jl) is an interpreter for the small
  language. Its files are entries in a table in memory. It cannot touch the real disk,
  start a process or reach the network. Every line also has a step limit, so a loop that
  never ends is cut off.
- **A child is never run.** A new tribble is two files in the emulator's table. It is
  accepted by comparing it, byte for byte, with the parent. If it is identical there is
  nothing left to test, and if it is not, it failed.
- **Real bash is used once, on programs we wrote.** [`conform.jl`](conform.jl) checks that
  the emulator behaves like bash. It draws random programs from the grammar, never
  anything a tribble wrote, and runs them in bash inside
  [bubblewrap](https://github.com/containers/bubblewrap), with a read-only file system and
  no network.

If you extend this, keep that rule: tribble output goes to the emulator and nowhere else.

## How a tribble is made

1. **A scripted expert.** For every kind of request a few lines of ordinary code produce
   the right commands ([`tasks.jl`](tasks.jl)). For `spawn` the expert simply reads out the
   program.
2. **Imitation.** A fresh random task is drawn, the expert solves it, and the model is
   trained to predict the expert's next word. This is repeated 20,000 times with 64
   sessions each ([`agent.jl`](agent.jl)). Half of the sessions are `spawn`, because it has
   91 lines to learn where the others have three. Training the smallest tribble takes
   about 55 minutes on one laptop core. The model and the training code come from
   [PicoGPT.jl](https://github.com/tobiasosborne/PicoGPT.jl), a transformer written from
   scratch in Julia.
3. **Turning it into whole numbers.** The trained model uses decimal fractions,
   exponentials and square roots. [`body.jl`](body.jl) converts it into a version that uses
   only whole numbers, with addition, multiplication and division. Each weight is stored as
   a whole number of 256ths. Whole numbers are used because every awk then computes exactly
   the same thing. With decimals, an awk in a German locale reads `6.5` as `6`, and
   BusyBox awk has no exponential or square root at all.
4. **Short memory.** A `spawn` session is about 1,650 tokens long. The tribble reads only
   the request and the last 64 tokens, so a line costs the same however long the session
   is.

## What else was learned

These are from earlier experiments, before `spawn` existed. The vocabulary then had 63
words, so those weights no longer fit and are not in this repository.

- **Without `spawn`, the smallest tribble that solved all eight other kinds of request had
  1,959 parameters** (width 8, one block; 8,000 of 8,000 fresh tasks; an 8.4 kB weights
  file).
- **Training ends in one of two states, and luck decides which.** Either the model becomes
  essentially perfect, or it gets stuck on `find` with a blind habit: read every file, then
  move the last one, without ever comparing the word it read with the word it was asked
  for. That habit succeeds about 64% of the time. The same model shape can end in either
  state, depending only on the random starting numbers. So several attempts per size are
  needed before saying a size is too small.
- **Reward did not help.** Letting a stuck tribble practise on its own and rewarding it
  when the test passed (reinforcement learning, in [`reward.jl`](reward.jl)) never got it
  unstuck. It swapped one blind habit for another, and small models forgot how to write the
  loop. More imitation was better in every case tried.

## Run it yourself

You need [Julia](https://julialang.org) 1.11 or newer and an awk. The bash check also needs
bash and bubblewrap. From the top of the repository:

```
julia --project=tribbles -e 'using Pkg; Pkg.instantiate()'           # once: fetches PicoGPT.jl

julia --project=tribbles -t 1 tribbles/test.jl                        # the tests, about two minutes
julia --project=tribbles -t 1 tribbles/spawn.jl tribbles/weights/D16_H4_L1_s1    # does it make itself?
julia --project=tribbles -t 1 tribbles/train.jl 16 1 20000 1 4        # train one: width, blocks, steps, seed, heads
julia tribbles/conform.jl                                             # does the emulator agree with bash?
```

To talk to a tribble by hand, write a session to a file, with the request on the first
line, then for each step a line with only `$`, the command, and what it printed. End with
a `$`. Then:

```
awk -f tribbles/self.awk tribbles/weights/D16_H4_L1_s1.w - < session
```

It prints the next line. Read it; do not pipe it into a shell.

## The files

| File | What it is |
|---|---|
| [`tribble.awk`](tribble.awk) | The program, with comments. |
| [`self.awk`](self.awk) | The same program as a tribble types it: no comments, one space between words. This is the file that runs. |
| [`weights/`](weights) | Trained tribbles. `.w` is the whole-number file awk reads; `.f32` is the trained model before conversion. |
| [`world.jl`](world.jl) | The emulator: the language and its in-memory files. |
| [`tasks.jl`](tasks.jl) | The nine kinds of request, the test for each, and the scripted expert. |
| [`agent.jl`](agent.jl) | Training by imitation, and the model as an agent. |
| [`body.jl`](body.jl) | Conversion to whole numbers, and a Julia copy of the awk program that computes the same numbers. |
| [`spawn.jl`](spawn.jl) | The self-creation check. |
| [`train.jl`](train.jl) | Trains one tribble and writes its files. |
| [`reward.jl`](reward.jl) | Training by reward. |
| [`conform.jl`](conform.jl) | Compares the emulator with real bash. |
| [`test.jl`](test.jl) | The tests. |

## What this does not show

- **8,394 is an upper bound, not the minimum.** Only four sizes were trained, with one
  random start each, and the smallest of them worked. Smaller sizes have not been tried
  yet.
- **The tribble recites its program; it does not understand it.** It could not fix a bug in
  it or write a different one.
- **Copying the weights is allowed.** The weights hold the knowledge, and the tribble
  duplicates them with `cp`. Only the program is produced from memory.
- **It was taught by a script.** It has learned to imitate a fixed way of solving each
  task. It does not recover well from situations the script never produced.
- **The world is tiny.** Four file names, four words, one word per file.

## Words used here

- **Parameter, weight:** one of the numbers a model computes with. Training sets them.
- **Token:** one word of the tribble's vocabulary. `echo`, `>>`, `a` and `int(` are each
  one token.
- **Transformer:** the kind of neural network behind current language models. It reads a
  sequence of tokens and scores every possible next one.
- **Block, width, heads:** the size of a transformer. Width is how many numbers it keeps
  for each token it has read; a block is one round of processing; heads are the parts of a
  block that look back at earlier tokens.
- **Temperature:** how randomly the next word is chosen. At 0 the most likely word is
  always taken.
- **awk:** a small text-processing language present on practically every Unix system.
  BusyBox is a single program that provides awk and other tools on very small systems.
