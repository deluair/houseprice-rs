args <- commandArgs(trailingOnly=TRUE)
p <- read.csv(args[1],header=FALSE)
reps <- as.integer(args[2])
n <- as.integer(args[3])
y <- p[[3]]
key <- p[[1]]*n+p[[2]]
group <- cumsum(c(TRUE,diff(key)!=0))
keep <- !duplicated(group)
i <- p[[1]][keep]+1
j <- p[[2]][keep]+1
freq <- tabulate(group)
D <- (diag(n)[j,]-diag(n)[i,])[,-1]
h <- (j-i)/n
Z <- cbind(1,h,h*h)
fit <- function(wrs) {
  sy <- drop(rowsum(y,group,reorder=FALSE))
  b <- solve(crossprod(D,D*freq),crossprod(D,sy))
  if (wrs) {
    residual <- y-drop(D%*%b)[group]
    ss <- drop(rowsum(residual^2,group,reorder=FALSE))
    coef <- solve(crossprod(Z,Z*freq),crossprod(Z,ss))
    w <- 1/pmax(drop(Z%*%coef),max(1e-14,sum(ss)/length(y)*1e-6))
    b <- solve(crossprod(D,D*(w*freq)),crossprod(D,sy*w))
  }
  c(0,b)
}
for (wrs in c(FALSE,TRUE)) {
  for (run in 0:9) {
    t0 <- proc.time()[3]
    for (k in seq_len(reps)) b <- fit(wrs)
    ms <- (proc.time()[3]-t0)*1000/reps
    if (run>0) cat(sprintf("%.12g\n",ms))
  }
  cat(sprintf("%.17g\n",b))
}
