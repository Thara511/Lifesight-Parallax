# Regression tests for the LifeX CI fixes in GeoLift.
# See PATCH_NOTES_LIFEX.md for context.

test_that("type_of_test two_sided uses abs(sum(x)), not sum(abs(x))", {
  f_new <- type_of_test("two_sided")
  f_legacy <- type_of_test("two_sided_legacy")

  x <- c(3, -2, 5, -1)
  expect_equal(f_new(x), abs(sum(x)))       # |3 - 2 + 5 - 1| = 5
  expect_equal(f_legacy(x), sum(abs(x)))    # |3| + |-2| + |5| + |-1| = 11
  expect_false(isTRUE(all.equal(f_new(x), f_legacy(x))))
})

test_that("one-sided alternatives unchanged", {
  fp <- type_of_test("one_sided", "positive")
  fn <- type_of_test("one_sided", "negative")
  x <- c(3, -2, 5, -1)
  expect_equal(fp(x), sum(x))
  expect_equal(fn(x), -sum(x))
})

test_that("TwoSidedCI is exported and callable", {
  expect_true(exists("TwoSidedCI", mode = "function"))
})
