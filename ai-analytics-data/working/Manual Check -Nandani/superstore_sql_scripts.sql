-- =====================================================================
-- Superstore test questions: SQL scripts for MySQL Workbench
-- AI Business Analytics Assistant research team, 2 October 2026
-- Run section by section with Ctrl+Enter (statement at cursor).
-- =====================================================================

-- 1. Create the database
CREATE DATABASE IF NOT EXISTS superstore;
USE superstore;
SET GLOBAL local_infile = 1;

-- 2. Load the CSV
--    Option A: use the Table Data Import Wizard to create superstore.orders_raw (see guide 1.2).
--    Option B (only if the wizard imports fewer than 9994 rows): remove the /* and */ lines below,
--    set the file path, and run. Needs local_infile switched on (see guide 1.3).

DROP TABLE IF EXISTS orders_raw;
CREATE TABLE orders_raw (
  `Row ID`        VARCHAR(10),
  `Order ID`      VARCHAR(20),
  `Order Date`    VARCHAR(12),
  `Ship Date`     VARCHAR(12),
  `Ship Mode`     VARCHAR(20),
  `Customer ID`   VARCHAR(20),
  `Customer Name` VARCHAR(60),
  `Segment`       VARCHAR(20),
  `Country`       VARCHAR(30),
  `City`          VARCHAR(40),
  `State`         VARCHAR(30),
  `Postal Code`   VARCHAR(10),
  `Region`        VARCHAR(10),
  `Product ID`    VARCHAR(20),
  `Category`      VARCHAR(20),
  `Sub-Category`  VARCHAR(20),
  `Product Name`  VARCHAR(255),
  `Sales`         VARCHAR(20),
  `Quantity`      VARCHAR(10),
  `Discount`      VARCHAR(10),
  `Profit`        VARCHAR(20)
);

LOAD DATA LOCAL INFILE 'C:/Users/nanda/Desktop/AI Business Analytics Assistant/ai-analytics-data/raw/Superstore Dataset/Sample - Superstore.csv'
INTO TABLE orders_raw
CHARACTER SET latin1
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES;

SELECT COUNT(*) AS rows_loaded FROM orders_raw;


-- 3. Build the clean table
USE superstore;

DROP TABLE IF EXISTS orders;
CREATE TABLE orders AS
SELECT
  CAST(`Row ID` AS UNSIGNED)                              AS row_id,
  `Order ID`                                              AS order_id,
  STR_TO_DATE(`Order Date`, '%m/%d/%Y')                   AS order_date,
  STR_TO_DATE(`Ship Date`,  '%m/%d/%Y')                   AS ship_date,
  `Ship Mode`                                             AS ship_mode,
  `Customer ID`                                           AS customer_id,
  `Customer Name`                                         AS customer_name,
  `Segment`                                               AS segment,
  `Country`                                               AS country,
  `City`                                                  AS city,
  `State`                                                 AS state,
  CAST(`Postal Code` AS CHAR(10))                         AS postal_code,
  `Region`                                                AS region,
  `Product ID`                                            AS product_id,
  `Category`                                              AS category,
  `Sub-Category`                                          AS sub_category,
  `Product Name`                                          AS product_name,
  CAST(`Sales`    AS DECIMAL(12,4))                       AS sales,
  CAST(`Quantity` AS UNSIGNED)                            AS quantity,
  CAST(`Discount` AS DECIMAL(4,2))                        AS discount,
  CAST(REPLACE(`Profit`, '\r', '') AS DECIMAL(12,4))      AS profit,
  YEAR(STR_TO_DATE(`Order Date`, '%m/%d/%Y'))             AS order_year,
  DATE_FORMAT(STR_TO_DATE(`Order Date`, '%m/%d/%Y'), '%Y-%m')          AS order_month,
  CONCAT('Q', QUARTER(STR_TO_DATE(`Order Date`, '%m/%d/%Y')))          AS order_quarter,
  CASE
    WHEN CAST(`Discount` AS DECIMAL(4,2)) = 0    THEN '0%'
    WHEN CAST(`Discount` AS DECIMAL(4,2)) <= 0.2 THEN '1-20%'
    WHEN CAST(`Discount` AS DECIMAL(4,2)) <= 0.4 THEN '21-40%'
    ELSE 'Over 40%'
  END                                                     AS discount_band,
  CAST(`Sales` AS DECIMAL(12,4)) - CAST(REPLACE(`Profit`, '\r', '') AS DECIMAL(12,4)) AS cost
FROM orders_raw;

ALTER TABLE orders ADD PRIMARY KEY (row_id);

-- 4. Load checks (expect 9994 rows, 5009 orders, 0 unreadable dates)
SELECT
  COUNT(*)                   AS row_count,
  COUNT(DISTINCT order_id)   AS distinct_orders,
  SUM(order_date IS NULL)    AS unreadable_dates,
  MIN(order_date)            AS first_order,
  MAX(order_date)            AS last_order,
  SUM(sales)                 AS total_sales,
  SUM(profit)                AS total_profit,
  SUM(quantity)              AS total_quantity
FROM orders;

-- 5. The 20 questions

-- Q01 (Simple total): What were total sales in 2017?
SELECT SUM(sales) AS total_sales_2017
FROM orders
WHERE order_year = 2017;


-- Q02 (Simple total): What was the total profit in 2015?
SELECT SUM(profit) AS total_profit_2015
FROM orders
WHERE order_year = 2015;

select * from orders;

-- Q03 (Simple total): How many orders were placed in 2016?

SELECT COUNT(DISTINCT order_id) AS num_orders_2016,
       COUNT(*)                 AS order_lines_2016
FROM orders
WHERE order_year = 2016;


-- Q04 (Simple total): How many units of Furniture were sold in the West region in 2017?
SELECT SUM(quantity) AS units
FROM orders
WHERE category = 'Furniture'
  AND region = 'West'
  AND order_year = 2017;


-- Q05 (Simple total): What is the average discount on Technology products?
SELECT AVG(discount) AS avg_discount
FROM orders
WHERE category = 'Technology';


-- Q06 (Comparison): Which region made the most profit in 2017, and how much?
SELECT region, SUM(profit) AS total_profit_2017
FROM orders
WHERE order_year = 2017
GROUP BY region
ORDER BY total_profit_2017 DESC;


-- Q07 (Comparison): Which customer segment brought in the most sales overall?
SELECT segment,
       SUM(sales) AS total_sales,
       SUM(sales) / (SELECT SUM(sales) FROM orders) AS share_of_total
FROM orders
GROUP BY segment
ORDER BY total_sales DESC;


-- Q08 (Comparison): By what percentage did sales grow from 2016 to 2017?
SELECT
  SUM(CASE WHEN order_year = 2016 THEN sales ELSE 0 END) AS sales_2016,
  SUM(CASE WHEN order_year = 2017 THEN sales ELSE 0 END) AS sales_2017,
  ( SUM(CASE WHEN order_year = 2017 THEN sales ELSE 0 END)
  - SUM(CASE WHEN order_year = 2016 THEN sales ELSE 0 END) )
  / SUM(CASE WHEN order_year = 2016 THEN sales ELSE 0 END) AS growth
FROM orders;


-- Q09 (Comparison): Which shipping mode is used for the most orders?
SELECT ship_mode, COUNT(DISTINCT order_id) AS num_orders
FROM orders
GROUP BY ship_mode
ORDER BY num_orders DESC;


-- Q10 (Trend): How did monthly sales change during 2017? Which month was highest and which was lowest?
SELECT order_month, SUM(sales) AS total_sales
FROM orders
WHERE order_year = 2017
GROUP BY order_month
ORDER BY order_month;

-- highest month (change DESC to ASC for the lowest month)
SELECT order_month, SUM(sales) AS total_sales
FROM orders
WHERE order_year = 2017
GROUP BY order_month
ORDER BY total_sales ASC
LIMIT 1;


-- Q11 (Trend): Which quarter has the highest sales in each year?
SELECT order_year,
  SUM(CASE WHEN order_quarter = 'Q1' THEN sales ELSE 0 END) AS q1,
  SUM(CASE WHEN order_quarter = 'Q2' THEN sales ELSE 0 END) AS q2,
  SUM(CASE WHEN order_quarter = 'Q3' THEN sales ELSE 0 END) AS q3,
  SUM(CASE WHEN order_quarter = 'Q4' THEN sales ELSE 0 END) AS q4
FROM orders
GROUP BY order_year
ORDER BY order_year;

WITH q AS (
  SELECT order_year, order_quarter, SUM(sales) AS total_sales
  FROM orders
  GROUP BY order_year, order_quarter
), ranked AS (
  SELECT q.*,
         RANK() OVER (PARTITION BY order_year ORDER BY total_sales DESC) AS rnk
  FROM q
)
SELECT order_year, order_quarter AS top_quarter, total_sales
FROM ranked
WHERE rnk = 1
ORDER BY order_year;


-- Q12 (Trend): How has yearly profit changed from 2014 to 2017?
WITH y AS (
  SELECT order_year, SUM(profit) AS total_profit
  FROM orders
  GROUP BY order_year
)
SELECT order_year,
       total_profit,
       (total_profit - LAG(total_profit) OVER (ORDER BY order_year))
       / LAG(total_profit) OVER (ORDER BY order_year) AS change_from_previous
FROM y
ORDER BY order_year;



-- Q13 (Ranking): Which 5 sub-categories made the most profit overall?
SELECT sub_category, SUM(profit) AS total_profit
FROM orders
GROUP BY sub_category
ORDER BY total_profit DESC
LIMIT 5;


-- Q14 (Ranking): Which 3 states lost the most money overall?
SELECT state, SUM(profit) AS total_profit
FROM orders
GROUP BY state
ORDER BY total_profit ASC
LIMIT 3;


-- Q15 (Why): Why is Furniture's profit so low compared with its sales?
-- Q15a: margin by category
SELECT category,
       SUM(sales)  AS total_sales,
       SUM(profit) AS total_profit,
       SUM(profit) / SUM(sales) AS margin
FROM orders
GROUP BY category
ORDER BY margin;

-- Q15b: Furniture by sub-category (loss-makers first)
SELECT sub_category,
       SUM(sales)  AS total_sales,
       SUM(profit) AS total_profit,
       SUM(profit) / SUM(sales) AS margin
FROM orders
WHERE category = 'Furniture'
GROUP BY sub_category
ORDER BY total_profit;

-- Q15c: Furniture profit by sub-category and discount band
SELECT sub_category,
       discount_band,
       COUNT(*)    AS num_lines,
       SUM(profit) AS total_profit
FROM orders
WHERE category = 'Furniture'
GROUP BY sub_category, discount_band
ORDER BY sub_category, discount_band;


-- Q16 (Why): Why did profit fall in April 2017 compared with March 2017?
-- Q16 step 0: month-on-month profit change in 2017
WITH m AS (
  SELECT order_month, SUM(profit) AS total_profit
  FROM orders
  WHERE order_year = 2017
  GROUP BY order_month
)
SELECT order_month,
       total_profit,
       total_profit - LAG(total_profit) OVER (ORDER BY order_month) AS change_from_previous_month
FROM m
ORDER BY order_month;

-- Q16a: total sales and profit, March vs April
SELECT order_month, SUM(sales) AS total_sales, SUM(profit) AS total_profit
FROM orders
WHERE order_month IN ('2017-03', '2017-04')
GROUP BY order_month
ORDER BY order_month;

-- Q16b: which regions drove the change
-- (for Q16c and Q16d, replace both 'region' words with category, then sub_category)
WITH g AS (
  SELECT sub_category AS grp,
         SUM(CASE WHEN order_month = '2017-03' THEN profit ELSE 0 END) AS march,
         SUM(CASE WHEN order_month = '2017-04' THEN profit ELSE 0 END) AS april
  FROM orders
  WHERE order_month IN ('2017-03', '2017-04')
  GROUP BY sub_category
)
SELECT grp,
       march,
       april,
       april - march AS change_in_profit,
       (april - march) / SUM(april - march) OVER () AS share_of_total_change
FROM g
ORDER BY change_in_profit;


-- Q17 (Why): How do discounts affect profit? Why do some orders lose money?
SELECT discount_band,
       SUM(sales)  AS total_sales,
       SUM(profit) AS total_profit,
       COUNT(*)    AS num_lines,
       SUM(profit) / SUM(sales) AS margin
FROM orders
GROUP BY discount_band
ORDER BY discount_band;


-- Q18 (What if): What would 2017 profit have been if no discount had been above 20%?
SELECT
  SUM(profit) AS actual_profit_2017,
  SUM(sales / (1 - discount) * (1 - LEAST(discount, 0.20)) - cost) AS what_if_profit_2017,
  SUM(sales / (1 - discount) * (1 - LEAST(discount, 0.20)) - cost)
    - SUM(profit) AS difference
FROM orders
WHERE order_year = 2017;

-- sanity check: lines with discount <= 20% must be unchanged (expect 0)
SELECT SUM(sales / (1 - discount) * (1 - LEAST(discount, 0.20)) - cost - profit)
       AS should_be_zero
FROM orders
WHERE discount <= 0.20;


-- Q19 (Ambiguous): What are our best products?
-- best by sales
SELECT product_name, SUM(sales) AS total_sales
FROM orders
GROUP BY product_name
ORDER BY total_sales DESC
LIMIT 1;

SELECT product_name, SUM(profit) AS total_profit
FROM orders
GROUP BY product_name
ORDER BY total_profit DESC
LIMIT 1;

SELECT product_name, SUM(quantity) AS units
FROM orders
GROUP BY product_name
ORDER BY units DESC
LIMIT 1;


-- Q20 (Ambiguous): How did we do recently?
SELECT order_month, SUM(sales) AS total_sales, SUM(profit) AS total_profit
FROM orders
WHERE order_month IN ('2017-11', '2017-12')
GROUP BY order_month
ORDER BY order_month;

SELECT
  ( SUM(CASE WHEN order_month = '2017-12' THEN sales ELSE 0 END)
  - SUM(CASE WHEN order_month = '2017-11' THEN sales ELSE 0 END) )
  / SUM(CASE WHEN order_month = '2017-11' THEN sales ELSE 0 END) AS sales_change,
  ( SUM(CASE WHEN order_month = '2017-12' THEN profit ELSE 0 END)
  - SUM(CASE WHEN order_month = '2017-11' THEN profit ELSE 0 END) )
  / SUM(CASE WHEN order_month = '2017-11' THEN profit ELSE 0 END) AS profit_change
FROM orders
WHERE order_month IN ('2017-11', '2017-12');
