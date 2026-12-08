WITH obs_orders AS (
    SELECT
        c.customer_unique_id,
        c.customer_state,
        o.order_id,
        o.order_purchase_timestamp,
        ROUND(
            julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date),
            2
        ) AS delivery_delay_days,
        ROUND(
            julianday(o.order_purchase_timestamp) - julianday(
                LAG(o.order_purchase_timestamp) OVER (
                    PARTITION BY c.customer_unique_id
                    ORDER BY o.order_purchase_timestamp
                )
            ),
            2
        ) AS days_since_prev_order
    FROM orders o
    JOIN customers c
        ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
      AND o.order_purchase_timestamp < '2017-09-01'
),

-- CTE 2A: Pre-aggregate payments at order_id level (prevents Cartesian row multiplication)
order_payments_agg AS (
    SELECT
        order_id,
        MAX(payment_installments) AS max_installments,
        MAX(CASE WHEN payment_sequential = 1 THEN payment_type END) AS primary_payment_type,
        MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END) AS used_voucher
    FROM order_payments
    GROUP BY order_id
),

-- CTE 2B: Join order_items + products + pre-aggregated payments at order_id level
order_financials AS (
    SELECT
        oi.order_id,
        COUNT(oi.order_item_id) AS item_count,
        COUNT(DISTINCT oi.seller_id) AS distinct_sellers,
        ROUND(SUM(oi.price), 2) AS order_spend,
        ROUND(SUM(oi.freight_value), 2) AS order_freight,
        MAX(op.max_installments) AS max_installments,
        MAX(op.primary_payment_type) AS primary_payment_type,
        MAX(op.used_voucher) AS used_voucher,
        MAX(p.product_category_name) AS top_category,
        ROUND(AVG(p.product_photos_qty), 2) AS avg_photos_qty,
        ROUND(AVG(p.product_weight_g), 1) AS avg_weight_g
    FROM order_items oi
    LEFT JOIN products p
        ON oi.product_id = p.product_id
    LEFT JOIN order_payments_agg op
        ON oi.order_id = op.order_id
    GROUP BY oi.order_id
),

-- CTE 2C: Aggregate review scores, bad reviews, and written comment engagement
order_reviews_agg AS (
    SELECT
        order_id,
        ROUND(AVG(review_score), 2) AS review_score,
        MAX(CASE WHEN review_score <= 2 THEN 1 ELSE 0 END) AS is_bad_review,
        MAX(
            CASE
                WHEN review_comment_message IS NOT NULL
                 AND TRIM(review_comment_message) != ''
                THEN 1 ELSE 0
            END
        ) AS has_written_review
    FROM order_reviews
    GROUP BY order_id
),

-- CTE 3A: Roll up all observation-window orders to 1 row per unique human customer
customer_features AS (
    SELECT
        o.customer_unique_id,
        MAX(o.customer_state) AS customer_state,
        COALESCE(MAX(f.primary_payment_type), 'unknown') AS primary_payment_type,
        COALESCE(MAX(f.top_category), 'unknown') AS primary_category,
        COUNT(DISTINCT o.order_id) AS total_orders,
        SUM(COALESCE(f.distinct_sellers, 1)) AS total_sellers_used,
        ROUND(SUM(COALESCE(f.order_spend, 0)), 2) AS total_spend,
        ROUND(AVG(COALESCE(f.order_spend, 0)), 2) AS avg_order_value,
        ROUND(SUM(COALESCE(f.order_freight, 0)), 2) AS total_freight,
        ROUND(
            SUM(COALESCE(f.order_freight, 0)) / NULLIF(SUM(COALESCE(f.order_spend, 0)), 0),
            4
        ) AS freight_ratio,
        ROUND(AVG(COALESCE(f.item_count, 1)), 2) AS avg_items_per_order,
        MAX(COALESCE(f.max_installments, 1)) AS max_installments,
        MAX(COALESCE(f.used_voucher, 0)) AS used_voucher,
        ROUND(AVG(f.avg_photos_qty), 2) AS avg_product_photos,
        ROUND(AVG(f.avg_weight_g), 1) AS avg_product_weight_g,
        ROUND(AVG(r.review_score), 2) AS avg_review_score,
        SUM(COALESCE(r.is_bad_review, 0)) AS bad_review_count,
        MAX(COALESCE(r.has_written_review, 0)) AS has_written_review,
        ROUND(AVG(o.delivery_delay_days), 2) AS avg_delivery_delay_days,
        SUM(CASE WHEN o.delivery_delay_days > 0 THEN 1 ELSE 0 END) AS late_delivery_count,
        ROUND(AVG(o.days_since_prev_order), 2) AS avg_days_between_orders,
        ROUND(julianday('2017-09-01') - julianday(MAX(o.order_purchase_timestamp)), 1) AS recency_days,
        ROUND(julianday('2017-09-01') - julianday(MIN(o.order_purchase_timestamp)), 1) AS tenure_days
    FROM obs_orders o
    LEFT JOIN order_financials f
        ON o.order_id = f.order_id
    LEFT JOIN order_reviews_agg r
        ON o.order_id = r.order_id
    GROUP BY o.customer_unique_id
),

-- CTE 3B: Identify customers who returned and placed a delivered order on/after 2017-09-01
future_activity AS (
    SELECT DISTINCT
        c.customer_unique_id
    FROM orders o
    JOIN customers c
        ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
      AND o.order_purchase_timestamp >= '2017-09-01'
)

SELECT
    cf.*,
    CASE WHEN fa.customer_unique_id IS NULL THEN 1 ELSE 0 END AS churn
FROM customer_features cf
LEFT JOIN future_activity fa
    ON cf.customer_unique_id = fa.customer_unique_id;