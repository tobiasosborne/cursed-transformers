# A tribble's body: the model, in awk.     awk -f tribble.awk weights - < session
#
# It reads a session that ends at a prompt and prints the next line, one word per line.
# The weights file holds the shape, two scales and the reach (D H L F W A T), then the
# words (the third is the end of a line), then integers: the turning numbers of the
# positional code and every parameter. Of the session it reads the request (the first
# line) and the last T tokens, no more. Nothing here knows what the words mean, and all
# arithmetic is on whole numbers. See body.jl.
#
# This is also the text a tribble types to make another one. `self.awk` is this program as
# it is typed: the comments gone, one space between words (tasks.jl makes it). So it is
# kept short in words. There are no local variables: no function is called while another's
# are in use. Loops count down where the order does not matter. No line is longer than 28
# words.
function n() {                                  # Y = A (X - mean) / rms
  m = s = 0
  for (i = D; i--;) m += X[i]
  m = int(m / D)
  for (i = D; i--;) {
    Y[i] = X[i] - m
    s += Y[i] * Y[i]
  }
  s = int(s / D) + 1
  i = s
  do {                                          # Newton: q = the whole part of the root of s
    q = i
    i = int((q + s / q) / 2)
  } while (i < q)
  for (i = D; i--;) Y[i] = int(Y[i] * A / q)
}
function a(r, c, I, O, N) {                     # O = N + (M I + A b) / W; M has r rows, c columns, at w[o]
  for (i = r; i--;) {                           # (N left out is zero)
    s = w[o+r*c+i] * A
    for (j = c; j--;) s += w[o+j*r+i] * I[j]
    O[i] = N[i] + int(s / W)
  }
  o += r * c + r
}
function f(u) {                                 # read token u; the likeliest next token
  for (i = D; i--;)
    X[i] = int(w[u*D+i] * A / W) + int(P[i] / A)
  for (i = 0; i < D; i += 2) {                  # turn each pair of the positional code
    s = P[i]; z = P[i+1]
    P[i] = int((s * w[i+1] + z * w[i]) / A / A)
    P[i+1] = int((z * w[i+1] - s * w[i]) / A / A)
  }
  o = D * (V + 1)
  for (l = 0; l < L; l++) {
    n(); a(3 * D, D, Y, Q)
    for (i = D; i < 3 * D; i++) K[y++] = Q[i]   # keep this column's keys and values
    for (h = 0; h < D; h += R) {                # each head has R of the D numbers
      for (j = t + 1; j--;) {                   # scores, in bits
        v = j * G + l * 2 * D
        s = 0
        for (i = h + R; i-- > h;) s += Q[i] * K[v+i]
        S[j] = s
        if (j == t || s > m) m = s
      }
      z = 0
      for (j = t + 1; j--;) {                   # weights: 2^-(bits below the best)
        e = int((m - S[j]) / A); x = e % A
        for (s = 1; e >= A; e -= A) s += s
        x = 64 * A * A - 43 * A * x + 11 * x * x
        z += S[j] = int(x / s)
      }
      for (i = h + R; i-- > h;) {
        v = l * 2 * D + D + i
        s = 0
        for (j = t + 1; j--;) s += S[j] * K[j*G+v]
        O[i] = int(s / z)
      }
    }
    a(D, D, O, X, X)
    n(); a(F, D, Y, U)
    for (i = F; i--;) if (U[i] < 0) U[i] = 0
    a(D, F, U, X, X)
  }
  n(); a(V, D, Y, Z)
  j = 0
  for (i = V; i--;) if (Z[i] >= Z[j]) j = i
  t++
  return j + 1
}
FNR == NR {                                     # the weights file
  if (NR == 1) {
    D = $1; H = $2; L = $3; F = $4
    W = $5; A = $6; T = $7
  } else if (NR == 2)
    for (i = V = NF; i; i--) { c[$i] = i; d[i] = $i }
  else
    for (i = 1; i <= NF; i++) w[p++] = $i
  next
}
{                                               # the session
  for (i = 1; i <= NF; i++) B[b++] = c[$i]
  if ($0 != "$") B[b++] = 3                     # the prompt has no newline after it
  if (E < 1) E = b                              # where the request ends
}
END {
  G = 2 * D * L; R = D / H
  for (i = 1; i < D; i += 2) P[i] = A * A
  for (k = 0; k < b; k++)
    if (k < E || k >= b - T) g = f(B[k])
  for (k = 0; g != 3 && k++ < 36; g = f(g)) print d[g]
}
