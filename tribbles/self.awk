function n( ) {
m = s = 0
for ( i = D ; i -- ; ) m += X [ i ]
m = int( m / D )
for ( i = D ; i -- ; ) {
Y [ i ] = X [ i ] - m
s += Y [ i ] * Y [ i ]
}
s = int( s / D ) + 1
i = s
do {
q = i
i = int( ( q + s / q ) / 2 )
} while ( i < q )
for ( i = D ; i -- ; ) Y [ i ] = int( Y [ i ] * A / q )
}
function a( r , c , I , O , N ) {
for ( i = r ; i -- ; ) {
s = w [ o + r * c + i ] * A
for ( j = c ; j -- ; ) s += w [ o + j * r + i ] * I [ j ]
O [ i ] = N [ i ] + int( s / W )
}
o += r * c + r
}
function f( u ) {
for ( i = D ; i -- ; )
X [ i ] = int( w [ u * D + i ] * A / W ) + int( P [ i ] / A )
for ( i = 0 ; i < D ; i += 2 ) {
s = P [ i ] ; z = P [ i + 1 ]
P [ i ] = int( ( s * w [ i + 1 ] + z * w [ i ] ) / A / A )
P [ i + 1 ] = int( ( z * w [ i + 1 ] - s * w [ i ] ) / A / A )
}
o = D * ( V + 1 )
for ( l = 0 ; l < L ; l ++ ) {
n( ) ; a( 3 * D , D , Y , Q )
for ( i = D ; i < 3 * D ; i ++ ) K [ y ++ ] = Q [ i ]
for ( h = 0 ; h < D ; h += R ) {
for ( j = t + 1 ; j -- ; ) {
v = j * G + l * 2 * D
s = 0
for ( i = h + R ; i -- > h ; ) s += Q [ i ] * K [ v + i ]
S [ j ] = s
if ( j == t || s > m ) m = s
}
z = 0
for ( j = t + 1 ; j -- ; ) {
e = int( ( m - S [ j ] ) / A ) ; x = e % A
for ( s = 1 ; e >= A ; e -= A ) s += s
x = 64 * A * A - 43 * A * x + 11 * x * x
z += S [ j ] = int( x / s )
}
for ( i = h + R ; i -- > h ; ) {
v = l * 2 * D + D + i
s = 0
for ( j = t + 1 ; j -- ; ) s += S [ j ] * K [ j * G + v ]
O [ i ] = int( s / z )
}
}
a( D , D , O , X , X )
n( ) ; a( F , D , Y , U )
for ( i = F ; i -- ; ) if ( U [ i ] < 0 ) U [ i ] = 0
a( D , F , U , X , X )
}
n( ) ; a( V , D , Y , Z )
j = 0
for ( i = V ; i -- ; ) if ( Z [ i ] >= Z [ j ] ) j = i
t ++
return j + 1
}
FNR == NR {
if ( NR == 1 ) {
D = $1 ; H = $2 ; L = $3 ; F = $4
W = $5 ; A = $6 ; T = $7
} else if ( NR == 2 )
for ( i = V = NF ; i ; i -- ) { c [ $i ] = i ; d [ i ] = $i }
else
for ( i = 1 ; i <= NF ; i ++ ) w [ p ++ ] = $i
next
}
{
for ( i = 1 ; i <= NF ; i ++ ) B [ b ++ ] = c [ $i ]
if ( $0 != "$" ) B [ b ++ ] = 3
if ( E < 1 ) E = b
}
END {
G = 2 * D * L ; R = D / H
for ( i = 1 ; i < D ; i += 2 ) P [ i ] = A * A
for ( k = 0 ; k < b ; k ++ )
if ( k < E || k >= b - T ) g = f( B [ k ] )
for ( k = 0 ; g != 3 && k ++ < 36 ; g = f( g ) ) print d [ g ]
}
