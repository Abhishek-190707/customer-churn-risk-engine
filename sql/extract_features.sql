-- Customer-level churn features with a strict point-in-time cutoff.
--
-- Bind parameter: "cutoff", an ISO date string such as '2017-09-01'.
-- (Avoid writing the colon-prefixed parameter name in comments: SQLAlchemy would bind it.)
--
-- Every feature uses only information that was known BEFORE the cutoff:
--   * orders purchased before the cutoff
--   * deliveries completed before the cutoff (later deliveries -> "open order")
--   * reviews created before the cutoff
-- The label (churn) looks only at delivered orders purchased ON/AFTER the cutoff.

WITH obs_orders AS (
    SELECT
        c.customer_unique_id,
        c.customer_state,
        o.order_id,
        o.order_purchase_timestamp,
        CASE
            WHEN o.order_delivered_customer_date < :cutoff THEN 1 ELSE 0
        END AS delivered_by_cutoff,
        CASE
            WHEN o.order_delivered_customer_date < :cutoff
            THEN ROUND(
                julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date),
                2
            )
        END AS delivery_delay_days,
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
      AND o.order_purchase_timestamp < :cutoff
),

-- Payments pre-aggregated per order (prevents row multiplication in later joins)
order_payments_agg AS (
    SELECT
        order_id,
        MAX(payment_installments) AS max_installments,
        MAX(CASE WHEN payment_sequential = 1 THEN payment_type END) AS first_payment_type,
        MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END) AS used_voucher
    FROM order_payments
    GROUP BY order_id
),

-- Items + products pre-aggregated per order
order_items_agg AS (
    SELECT
        oi.order_id,
        COUNT(oi.order_item_id) AS item_count,
        ROUND(SUM(oi.price), 2) AS order_spend,
        ROUND(SUM(oi.freight_value), 2) AS order_freight,
        ROUND(AVG(p.product_photos_qty), 2) AS avg_photos_qty,
        ROUND(AVG(p.product_weight_g), 1) AS avg_weight_g
    FROM order_items oi
    LEFT JOIN products p
        ON oi.product_id = p.product_id
    GROUP BY oi.order_id
),

-- Reviews per order, counting only reviews written before the cutoff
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
    WHERE review_creation_date < :cutoff
    GROUP BY order_id
),

-- Most frequent product category per customer (by item count; ties -> alphabetical)
customer_category_mode AS (
    SELECT customer_unique_id, category AS primary_category
    FROM (
        SELECT
            o.customer_unique_id,
            p.product_category_name AS category,
            ROW_NUMBER() OVER (
                PARTITION BY o.customer_unique_id
                ORDER BY COUNT(*) DESC, p.product_category_name
            ) AS rn
        FROM obs_orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products p ON p.product_id = oi.product_id
        WHERE p.product_category_name IS NOT NULL
        GROUP BY o.customer_unique_id, p.product_category_name
    )
    WHERE rn = 1
),

-- Most frequent first-payment type per customer (by order count; ties -> alphabetical)
customer_payment_mode AS (
    SELECT customer_unique_id, payment_type AS primary_payment_type
    FROM (
        SELECT
            o.customer_unique_id,
            pa.first_payment_type AS payment_type,
            ROW_NUMBER() OVER (
                PARTITION BY o.customer_unique_id
                ORDER BY COUNT(*) DESC, pa.first_payment_type
            ) AS rn
        FROM obs_orders o
        JOIN order_payments_agg pa ON pa.order_id = o.order_id
        WHERE pa.first_payment_type IS NOT NULL
        GROUP BY o.customer_unique_id, pa.first_payment_type
    )
    WHERE rn = 1
),

-- Distinct sellers across ALL of a customer's observation-window orders
customer_sellers AS (
    SELECT
        o.customer_unique_id,
        COUNT(DISTINCT oi.seller_id) AS total_sellers_used
    FROM obs_orders o
    JOIN order_items oi ON oi.order_id = o.order_id
    GROUP BY o.customer_unique_id
),

-- One row per unique human customer
customer_features AS (
    SELECT
        o.customer_unique_id,
        MAX(o.customer_state) AS customer_state,
        COUNT(DISTINCT o.order_id) AS total_orders,
        ROUND(SUM(COALESCE(i.order_spend, 0)), 2) AS total_spend,
        ROUND(AVG(COALESCE(i.order_spend, 0)), 2) AS avg_order_value,
        ROUND(SUM(COALESCE(i.order_freight, 0)), 2) AS total_freight,
        ROUND(
            SUM(COALESCE(i.order_freight, 0)) / NULLIF(SUM(COALESCE(i.order_spend, 0)), 0),
            4
        ) AS freight_ratio,
        ROUND(AVG(COALESCE(i.item_count, 1)), 2) AS avg_items_per_order,
        MAX(COALESCE(pa.max_installments, 1)) AS max_installments,
        MAX(COALESCE(pa.used_voucher, 0)) AS used_voucher,
        ROUND(AVG(i.avg_photos_qty), 2) AS avg_product_photos,
        ROUND(AVG(i.avg_weight_g), 1) AS avg_product_weight_g,
        ROUND(AVG(r.review_score), 2) AS avg_review_score,
        SUM(COALESCE(r.is_bad_review, 0)) AS bad_review_count,
        MAX(COALESCE(r.has_written_review, 0)) AS has_written_review,
        ROUND(AVG(o.delivery_delay_days), 2) AS avg_delivery_delay_days,
        SUM(CASE WHEN o.delivery_delay_days > 0 THEN 1 ELSE 0 END) AS late_delivery_count,
        SUM(1 - o.delivered_by_cutoff) AS open_orders_at_cutoff,
        ROUND(AVG(o.days_since_prev_order), 2) AS avg_days_between_orders,
        ROUND(julianday(:cutoff) - julianday(MAX(o.order_purchase_timestamp)), 1) AS recency_days,
        ROUND(julianday(:cutoff) - julianday(MIN(o.order_purchase_timestamp)), 1) AS tenure_days
    FROM obs_orders o
    LEFT JOIN order_items_agg i ON i.order_id = o.order_id
    LEFT JOIN order_payments_agg pa ON pa.order_id = o.order_id
    LEFT JOIN order_reviews_agg r ON r.order_id = o.order_id
    GROUP BY o.customer_unique_id
),

-- Customers who placed a delivered order on/after the cutoff (= retained)
future_activity AS (
    SELECT DISTINCT
        c.customer_unique_id
    FROM orders o
    JOIN customers c
        ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
      AND o.order_purchase_timestamp >= :cutoff
)

SELECT
    cf.customer_unique_id,
    cf.customer_state,
    COALESCE(pm.primary_payment_type, 'unknown') AS primary_payment_type,
    COALESCE(cm.primary_category, 'unknown') AS primary_category,
    cf.total_orders,
    COALESCE(cs.total_sellers_used, 0) AS total_sellers_used,
    cf.total_spend,
    cf.avg_order_value,
    cf.total_freight,
    cf.freight_ratio,
    cf.avg_items_per_order,
    cf.max_installments,
    cf.used_voucher,
    cf.avg_product_photos,
    cf.avg_product_weight_g,
    cf.avg_review_score,
    cf.bad_review_count,
    cf.has_written_review,
    cf.avg_delivery_delay_days,
    cf.late_delivery_count,
    cf.open_orders_at_cutoff,
    cf.avg_days_between_orders,
    cf.recency_days,
    cf.tenure_days,
    CASE WHEN fa.customer_unique_id IS NULL THEN 1 ELSE 0 END AS churn
FROM customer_features cf
LEFT JOIN customer_payment_mode pm ON pm.customer_unique_id = cf.customer_unique_id
LEFT JOIN customer_category_mode cm ON cm.customer_unique_id = cf.customer_unique_id
LEFT JOIN customer_sellers cs ON cs.customer_unique_id = cf.customer_unique_id
LEFT JOIN future_activity fa ON fa.customer_unique_id = cf.customer_unique_id;
