# Annotation manual – intent recognition for Alza customer support

Czech version: [annotation_manual.md](annotation_manual.md).

## 1. Purpose and scope

The purpose of this manual is to standardise the assignment of Czech customer utterances to the classes (intents) defined in [intents_tree.py](intents_tree.py). An intent represents the user's goal, that is, what the user wants to achieve with a request.

The taxonomy contains 56 customer intents across five main categories and one special class, `oos` (out-of-scope), for utterances outside the domain. The domain in this project is Alza customer support, including related product questions, services and purchases.

The manual is intended for manual annotation and subsequent review of synthetic data. The existing synthetic data were generated for predefined intents; their labels were therefore assigned during generation, rather than through independent manual annotation. This manual was prepared afterwards as a draft set of rules for reviewing and further developing the dataset. Its creation alone does not mean that the existing utterances have been manually verified or that inter-annotator agreement has been measured.

The examples in the manual are newly created illustrative utterances, not quotations from the dataset. All example utterances are retained in the original Czech to match the language of the dataset. They may be shorter than the 15–60 word range used for synthetic generation; length is not an annotation criterion. The descriptions concern customer intents, not Alza's actual commercial terms.

## 2. General annotation rules

1. The unit of annotation is the entire customer message, even if it contains several sentences.
2. Assign exactly one leaf intent to an unambiguous utterance. Derive its main category from the taxonomy rather than annotating the category separately.
3. The customer's main goal determines the intent, not individual keywords or the product mentioned.
4. Politeness, colloquial language, spelling mistakes, missing diacritics and urgency do not change the intent.
5. Consider only the available text. Do not infer the order status, the service used, the website section or context from a previous conversation.
6. A specific intent takes precedence over a general one whenever its conditions are met in the text.
7. An unclear customer request is not automatically OOS. Set such an utterance aside for review.
8. When checking previously labelled data, preferably identify the intent without seeing the original label, then compare the two.

For example, the following Czech utterances express the same intent, `order_invoice_request`, despite their different styles:

- „Dobrý den, prosím o zaslání faktury.“
- „Hele, můžete mi poslat fakturu?“
- „potreboval bych poslat fakturu“

## 3. Annotation procedure

1. Read the entire message and determine what the user is requesting.
2. Decide whether the utterance relates to the domain.
3. Identify the corresponding main category and its leaf intent.
4. When deciding between two or more classes, apply the decision rules in Section 5.
5. Record the leaf intent identifier and its corresponding main category.
6. If the message cannot be classified unambiguously, flag it for manual review and briefly record the reason. Do not include it in the clean dataset yet.

### Record format

The resulting annotations follow the existing JSONL format (one object per line):

```json
{"text":"K objednávce mi nepřišla faktura, můžete mi ji poslat?","intent_id":"order_invoice_request","main_intent":"orders_and_payments"}
```

Preserve the existing `provider` and `model` fields for synthetic utterances. Store any manual review notes (e.g. disputed labels) separately so that the existing pipeline format is not changed.

## 4. Definitions of all intents

For each intent, the name, identifier, assignment criteria and two examples are provided. The negative example belongs to a different class and helps establish the boundary of the given intent.

### 4.1 Orders and payments — `orders_and_payments`

The customer is dealing with an order, its payment, delivery or related documents. Number of leaf intents: 11.

#### Requesting an invoice or credit note — `order_invoice_request`

- **When to assign:** Requesting the issue, re-sending or retrieval of an invoice or credit note. Obtaining the document is the defining criterion.
- **Positive example:** „K objednávce mi nepřišla faktura, můžete mi ji poslat?“
- **Negative example:** Kdy bude proplacen můj dobropis? → `order_invoice_or_credit_note_payment`.

#### Changing or extending an order — `order_change_or_extension`

- **When to assign:** Requesting a change to an existing order (e.g. items, details or delivery method) or an extension of its collection deadline.
- **Positive example:** „Můžete mi prodloužit rezervaci objednávky do pátku?“
- **Negative example:** Zmeškal jsem vyzvednutí vyřízené reklamace v AlzaBoxu. → `claim_alzabox_pickup_expired`.

#### Delayed order — `order_delay`

- **When to assign:** An order has not arrived by the expected date, and the customer asks about the delay or a revised delivery date.
- **Positive example:** „Zásilka měla dorazit včera, kdy ji skutečně dostanu?“
- **Negative example:** Jaké způsoby doručení nabízíte? → `order_delivery_options`.

#### Payment of an invoice or credit note — `order_invoice_or_credit_note_payment`

- **When to assign:** Paying an invoice or receiving the amount specified in an explicitly mentioned credit note. Simply obtaining the document does not qualify.
- **Positive example:** „Vystavili jste mi dobropis, kdy mi bude jeho částka vyplacena?“
- **Negative example:** Můžete mi dobropis znovu poslat e-mailem? → `order_invoice_request`.

#### Payment refund — `order_payment_refund`

- **When to assign:** Refunding an amount already paid, for example after cancelling an order, without requesting payment of a specific credit note.
- **Positive example:** „Zrušil jsem zaplacenou objednávku, kdy mi přijdou peníze zpět?“
- **Negative example:** Jak mám uhradit vystavenou fakturu? → `order_invoice_or_credit_note_payment`.

#### Delivery options — `order_delivery_options`

- **When to assign:** Asking about available delivery or collection methods, their prices or conditions.
- **Positive example:** „Lze notebook doručit do AlzaBoxu místo na adresu?“
- **Negative example:** Objednávka už má dva dny zpoždění. → `order_delay`.

#### Pay in Three — `order_pay_in_three`

- **When to assign:** Choosing to pay for a specific purchase in three parts, especially while placing an order or selecting a payment method.
- **Positive example:** „Jak v košíku zapnu platbu za telefon na tři části?“
- **Negative example:** Jaké jsou obecné podmínky služby Nákup na třetinku? → `services_pay_in_three`.

#### Digital content — `order_digital_content`

- **When to assign:** Delivery or activation of purchased digital products, licences or access codes.
- **Positive example:** „Zaplatil jsem elektronickou licenci, ale stále mi nepřišel aktivační klíč.“
- **Negative example:** Jaký software byste mi doporučili na úpravu fotografií? → `other_alzee_product_advice`.

#### Business purchase — `order_business_purchase`

- **When to assign:** Placing a specific business order and entering company billing details for that purchase.
- **Positive example:** „Jak při dokončení objednávky zadám IČO na fakturu?“
- **Negative example:** Kde si do profilu uložím firemní údaje pro budoucí nákupy? → `account_business_purchase`.

#### Phone and computer rental (Alza NEO) — `order_device_rental`

- **When to assign:** Initiating a specific device rental order through Alza NEO, particularly submitting a request or completing checkout.
- **Positive example:** „Chci si objednat pronájem tohoto notebooku přes NEO, jak dokončím objednávku?“
- **Negative example:** Jak probíhá ukončení již sjednaného pronájmu? → `services_device_rental`.

#### Purchase in instalments — `order_installment_purchase`

- **When to assign:** Purchasing goods in instalments or arranging this financing; explicitly paying in three parts and renting devices are excluded.
- **Positive example:** „Chci koupit televizi na dvanáct měsíčních splátek, jak mám postupovat?“
- **Negative example:** Jak při objednávce rozdělím platbu přesně na tři části? → `order_pay_in_three`.

### 4.2 Services — `services`

The customer is arranging, using or terminating additional Alza services. Number of leaf intents: 18.

#### AlzaPlus+ — `services_alzaplus`

- **When to assign:** Activating, using, renewing or cancelling AlzaPlus+ membership, or asking about its benefits.
- **Positive example:** „Členství AlzaPlus+ už nepotřebuji, jak ho ukončím?“
- **Negative example:** Jak využiji slevu z programu Alza Benefit? → `services_alza_benefit`.

#### Alza Benefit — `services_alza_benefit`

- **When to assign:** Information about the Alza Benefit programme, using its benefits or resolving related issues.
- **Positive example:** „Dostal jsem přístup k programu Alza Benefit, jak využiji jeho výhody?“
- **Negative example:** Jak obnovím členství AlzaPlus+? → `services_alzaplus`.

#### Phone and computer rental (Alza NEO) — `services_device_rental`

- **When to assign:** General information about the device rental service, or managing and terminating an existing rental agreement.
- **Positive example:** „Končí mi pronájem notebooku přes NEO, jak ho mám vrátit?“
- **Negative example:** Kde dokončím novou objednávku pronájmu v košíku? → `order_device_rental`.

#### Extended warranty — `services_extended_warranty`

- **When to assign:** Arranging, asking about the coverage of, or using an explicitly mentioned extended warranty.
- **Positive example:** „Mám sjednanou prodlouženou záruku, jak ji uplatním při závadě?“
- **Negative example:** Chci reklamovat vadný výrobek, žádnou doplňkovou službu nezmiňuji. → `claim_defective_goods`.

#### Withdrawal from an insurance agreement — `services_insurance_withdrawal`

- **When to assign:** Withdrawing from an insurance agreement. This does not cover filing an insurance claim.
- **Positive example:** „Chci odstoupit od smlouvy o pojištění telefonu, kam mám poslat žádost?“
- **Negative example:** Telefon se mi rozbil a chci využít pojištění. → `services_damage_and_theft_insurance`.

#### Damage and theft insurance — `services_damage_and_theft_insurance`

- **When to assign:** Information, arrangements or insurance claims concerning device damage or theft insurance.
- **Positive example:** „Ukradli mi pojištěný telefon, jak mám nahlásit pojistnou událost?“
- **Negative example:** Chci odstoupit od smlouvy o pojištění. → `services_insurance_withdrawal`.

#### 60-day returns — `services_return_within_sixty_days`

- **When to assign:** Asking about or using the additional 60-day return service; the connection to this particular service must be clear.
- **Positive example:** „K nákupu mám službu vrácení do 60 dnů, jak ji využiji?“
- **Negative example:** Zboží mi nevyhovuje, jak ho vrátím? → `return_goods`.

#### First-time setup — `services_initial_setup`

- **When to assign:** Arranging or using a first-time startup or basic device setup service.
- **Positive example:** „Objednal jsem si službu prvního spuštění notebooku, jak ji využiji?“
- **Negative example:** Jaký notebook je vhodný na studium? → `other_alzee_product_advice`.

#### Immediate replacement — `services_immediate_replacement`

- **When to assign:** Arranging or using the explicitly mentioned immediate replacement service for a defective product.
- **Positive example:** „Mám službu okamžité výměny a telefon přestal fungovat, jak ji uplatním?“
- **Negative example:** Jak založím běžnou reklamaci rozbitého telefonu? → `claim_defective_goods`.

#### Trade-in — `services_trade_in`

- **When to assign:** Trading in an old device or using it towards a new purchase through the Trade-in service; the main issue is not the bank account for the payout.
- **Positive example:** „Chci při nákupu nového telefonu využít výkup svého starého telefonu.“
- **Negative example:** Potřebuji opravit číslo účtu pro výplatu z výkupu. → `other_trade_in_bank_account`.

#### Pay in Three — `services_pay_in_three`

- **When to assign:** General terms and support for the Pay in Three service, including managing payments already arranged under that service.
- **Positive example:** „První platbu na třetinku jsem uhradil, kde najdu informace o další platbě?“
- **Negative example:** Jak při vytváření objednávky vyberu platbu na třetinku? → `order_pay_in_three`.

#### Gift wrapping — `services_gift_wrapping`

- **When to assign:** Ordering gift wrapping or resolving an issue with how the gift-wrapping service was provided.
- **Positive example:** „Můžete objednaná sluchátka zabalit jako dárek?“
- **Negative example:** Jaké jsou možnosti dopravy objednaných sluchátek? → `order_delivery_options`.

#### Shipment insurance — `services_shipment_insurance`

- **When to assign:** Arranging shipment insurance, asking about its terms or making a claim; the request specifically concerns transport insurance.
- **Positive example:** „Zásilku jsem měl pojištěnou, jak využiji pojištění po jejím poškození?“
- **Negative example:** Přišla mi poničená krabice a chci nahlásit poškození zásilky. → `claim_damaged_shipment`.

#### Built-in appliance installation — `services_built_in_appliance_installation`

- **When to assign:** Arranging, changing or resolving the installation of a built-in appliance.
- **Positive example:** „Chci objednat montáž nové vestavné myčky do kuchyňské linky.“
- **Negative example:** Potřebuji odvést starou myčku. → `old_appliance_collection`.

#### Television wall mounting — `services_tv_wall_mounting`

- **When to assign:** Arranging or resolving a television wall-mounting service.
- **Positive example:** „Mohu si k televizi objednat její montáž na zeď?“
- **Negative example:** Který nástěnný držák se hodí k mé televizi? → `other_alzee_product_advice`.

#### Solar power systems — `services_solar_power_systems`

- **When to assign:** Information or support concerning the solar power system service.
- **Positive example:** „Mám zájem o nabídku fotovoltaické elektrárny pro svůj dům.“
- **Negative example:** Jak funguje fotosyntéza? → `oos`.

#### Extended warranty or immediate replacement offer – telephone callback — `services_warranty_or_replacement_callback`

- **When to assign:** An explicit request for a telephone call about an offer of an extended warranty or immediate replacement.
- **Positive example:** „Zavolejte mi prosím s nabídkou prodloužené záruky.“
- **Negative example:** Co pokrývá moje prodloužená záruka? → `services_extended_warranty`.

#### Send it via AlzaBox — `services_send_via_alzabox`

- **When to assign:** Sending one's own parcel using the Pošli to Alzaboxem service, rather than receiving a regular order in a locker.
- **Positive example:** „Chci přes Pošli to Alzaboxem odeslat balík kamarádovi, jak postupovat?“
- **Negative example:** Mohu si nechat doručit svou objednávku do AlzaBoxu? → `order_delivery_options`.

### 4.3 Warranty claims and returns — `claims_and_returns`

The customer is dealing with a warranty claim, a return, an issue with a delivered shipment or collection of an old appliance. Number of leaf intents: 9.

#### Warranty claim status — `claim_status`

- **When to assign:** Checking the status, progress or estimated completion of an ongoing warranty claim.
- **Positive example:** „Před týdnem jsem reklamoval monitor, v jaké fázi je oprava?“
- **Negative example:** Reklamaci mi už uzavřeli, ale nesouhlasím s výsledkem. → `claim_completed_follow_up`.

#### Returning goods — `return_goods`

- **When to assign:** Returning purchased goods or asking about the return procedure; the main issue is not a defect, additional service or refund payment.
- **Positive example:** „Objednaná klávesnice mi nevyhovuje, jak ji mohu vrátit?“
- **Negative example:** Klávesnice nefunguje a chci ji reklamovat. → `claim_defective_goods`.

#### Submitting a warranty claim — `claim_defective_goods`

- **When to assign:** Initiating a standard warranty claim for a defective product, without a specific additional service or evident damage during transport.
- **Positive example:** „Notebook po měsíci přestal fungovat, potřebuji založit reklamaci.“
- **Negative example:** Po doručení jsem zjistil, že zásilka byla při přepravě poškozena. → `claim_damaged_shipment`.

#### Reporting a damaged shipment — `claim_damaged_shipment`

- **When to assign:** Reporting damage to a shipment or its contents discovered upon delivery, where the issue concerns damage to the shipment itself.
- **Positive example:** „Krabice po doručení byla promáčknutá a výrobek uvnitř praskl.“
- **Negative example:** Ve správně doručeném balíku chybí nabíječka. → `claim_incomplete_shipment`.

#### Reporting an incomplete shipment — `claim_incomplete_shipment`

- **When to assign:** An ordered item, component or accessory is missing from a delivered shipment.
- **Positive example:** „Dostal jsem notebook, ale v balení chybí napájecí adaptér.“
- **Negative example:** Místo objednaného notebooku jsem dostal jiný model. → `claim_wrong_goods`.

#### Receiving the wrong goods — `claim_wrong_goods`

- **When to assign:** The customer received a different product, model or variant from what was ordered.
- **Positive example:** „Objednal jsem černá sluchátka, ale dorazila mi bílá.“
- **Negative example:** Z objednaných dvou sluchátek dorazila jen jedny. → `claim_incomplete_shipment`.

#### Collection of old electrical appliances — `old_appliance_collection`

- **When to assign:** Arranging or resolving collection of an old electrical appliance, for example when a new one is delivered.
- **Positive example:** „Při dodání nové lednice potřebuji odvézt tu starou.“
- **Negative example:** Chci starý telefon vykoupit při nákupu nového. → `services_trade_in`.

#### Follow-up on a completed warranty claim — `claim_completed_follow_up`

- **When to assign:** A follow-up question or issue after a warranty claim has been completed, unless a more specific intent applies.
- **Positive example:** „Reklamaci jste už zamítli, jak mohu požádat o přezkoumání výsledku?“
- **Negative example:** Reklamace stále probíhá, kdy bude hotová? → `claim_status`.

#### Missed collection of a completed warranty claim at an AlzaBox — `claim_alzabox_pickup_expired`

- **When to assign:** Missing the deadline for collecting the item from a completed warranty claim at an AlzaBox and requesting next steps.
- **Positive example:** „Nestihl jsem z AlzaBoxu vyzvednout opravený telefon, kde si ho teď vyzvednu?“
- **Negative example:** Chci prodloužit lhůtu vyzvednutí nové objednávky. → `order_change_or_extension`.

### 4.4 My account — `my_account`

The customer is dealing with account access, personal data, promotional offers or other requests available in this section. Number of leaf intents: 6.

#### Forgotten password — `account_forgotten_password`

- **When to assign:** Restoring account access because of a forgotten password, including problems with password recovery.
- **Positive example:** „Zapomněl jsem heslo a nepřišel mi e-mail pro jeho obnovení.“
- **Negative example:** Potřebuji změnit doručovací adresu uloženou v profilu. → `account_personal_data`.

#### Personal data — `account_personal_data`

- **When to assign:** Managing, changing or processing the customer's personal data in their account, except for specific intents covering business details or marketing.
- **Positive example:** „Jak si v zákaznickém účtu změním své telefonní číslo?“
- **Negative example:** Jak si v účtu nastavím IČO pro firemní nákupy? → `account_business_purchase`.

#### Unsubscribing from promotional offers — `account_marketing_unsubscribe`

- **When to assign:** Requesting that marketing emails or promotional offers stop being sent.
- **Positive example:** „Přestaňte mi prosím posílat reklamní nabídky na e-mail.“
- **Negative example:** Chci ukončit členství AlzaPlus+. → `services_alzaplus`.

#### Business purchase — `account_business_purchase`

- **When to assign:** Setting up a business profile, saving company billing details in an account or managing an account for business purchases.
- **Positive example:** „Kde v zákaznickém profilu uložím firemní IČO a DIČ pro další nákupy?“
- **Negative example:** Jak zadám IČO pouze u této objednávky v košíku? → `order_business_purchase`.

#### Careers at Alza.cz — `account_careers`

- **When to assign:** Interest in employment at Alza, recruitment or job opportunities.
- **Positive example:** „Kde najdu volné pozice ve vašem skladu a jak se přihlásím?“
- **Negative example:** Naše firma vám chce nabídnout obchodní spolupráci. → `other_cooperation`.

#### Reporting illegal content — `account_report_illegal_content`

- **When to assign:** Reporting allegedly illegal content when the user explicitly asks how to submit the report through their customer account or the My Account section.
- **Positive example:** „Jak přes svůj zákaznický účet nahlásím recenzi, kterou považuji za nezákonnou?“
- **Negative example:** Jak nahlásím nezákonný obsah přes sekci Ostatní? → `other_report_illegal_content`.

### 4.5 Other — `other`

The customer is providing feedback, proposing cooperation, asking product questions or making other requests assigned to the Other section. Number of leaf intents: 12.

#### Bug report or improvement suggestion — `other_bug_report_or_suggestion`

- **When to assign:** Reporting a general technical issue with the website or a service, or suggesting an improvement, provided no more specific intent applies.
- **Positive example:** „Na webu mi nefunguje filtrování produktů, můžete to opravit?“
- **Negative example:** Mám zapomenuté heslo a nedaří se mi ho obnovit. → `account_forgotten_password`.

#### Cooperation — `other_cooperation`

- **When to assign:** Proposing or discussing cooperation with Alza, for example as a company, supplier or content creator.
- **Positive example:** „Rádi bychom vám nabídli spolupráci při distribuci našich produktů.“
- **Negative example:** Chtěl bych se u vás ucházet o zaměstnání. → `account_careers`.

#### Alza NEO payment due dates — `other_alza_neo_payment_due_dates`

- **When to assign:** Payment due dates, payments or payment issues for an existing Alza NEO rental.
- **Positive example:** „Kdy je splatná příští měsíční platba za můj pronajatý notebook?“
- **Negative example:** Jak mám notebook vrátit po skončení pronájmu? → `services_device_rental`.

#### Praise or complaint — `other_compliment_or_complaint`

- **When to assign:** General praise or a complaint about an experience with Alza, an employee or a service, where the primary request is not a specific remedy covered by another class.
- **Positive example:** „Rád bych pochválil zákaznickou podporu za vstřícné jednání.“
- **Negative example:** Chci napsat recenzi na konkrétní AlzaBox. → `other_branch_and_alzabox_reviews`.

#### Product price verification — `other_product_price_verification`

- **When to assign:** Requesting verification of the correct price of a specific product; this excludes simply selecting a product within a budget.
- **Positive example:** „Monitor má na stránce jinou cenu než v košíku, ověříte správnou částku?“
- **Negative example:** Doporučíte mi monitor do pěti tisíc korun? → `other_alzee_product_advice`.

#### Ring size selection — `other_ring_size_selection`

- **When to assign:** Advice on determining or choosing the correct ring size.
- **Positive example:** „Pomůžete mi vybrat velikost prstenu podle obvodu prstu?“
- **Negative example:** Jaké hodinky byste mi doporučili jako dárek? → `other_alzee_product_advice`.

#### Diplomatic sales — `other_diplomatic_sales`

- **When to assign:** Information or assistance concerning purchases under the special diplomatic sales arrangement.
- **Positive example:** „Jak u vás mohu nakoupit zboží v režimu diplomatického prodeje?“
- **Negative example:** Jak vystavím běžnou objednávku na firmu? → `order_business_purchase`.

#### Branch and AlzaBox reviews — `other_branch_and_alzabox_reviews`

- **When to assign:** Publishing or resolving a review of a particular branch or AlzaBox.
- **Positive example:** „Chtěl bych zanechat hodnocení AlzaBoxu na sídlišti, kde to lze udělat?“
- **Negative example:** Rád bych obecně pochválil vaši zákaznickou podporu. → `other_compliment_or_complaint`.

#### Alzee – product questions and advice — `other_alzee_product_advice`

- **When to assign:** Asking about product characteristics, compatibility, selection or use when no more specific intent applies.
- **Positive example:** „Hodí se tento monitor k mému notebooku přes USB-C?“
- **Negative example:** K monitoru mi v zásilce chybí objednaný kabel. → `claim_incomplete_shipment`.

#### Trade-in – bank account number — `other_trade_in_bank_account`

- **When to assign:** Submitting, changing or correcting the bank account used to receive a device trade-in payout.
- **Positive example:** „Zadal jsem chybné číslo účtu pro vyplacení výkupu telefonu, jak ho změním?“
- **Negative example:** Jak mohu využít výkup telefonu při nákupu nového? → `services_trade_in`.

#### Request for EUDR product information — `other_eudr_product_information`

- **When to assign:** Requesting information about a particular product in connection with EUDR requirements.
- **Positive example:** „Potřebuji k tomuto produktu podklady související s EUDR, můžete mi je poslat?“
- **Negative example:** Je tento produkt vyroben z recyklovaného materiálu? → `other_alzee_product_advice`.

#### Reporting illegal content — `other_report_illegal_content`

- **When to assign:** Reporting allegedly illegal content through a general channel or the Other section, without explicitly requesting submission through a customer account.
- **Positive example:** „Našel jsem recenzi, kterou považuji za nezákonnou, jak ji mohu nahlásit?“
- **Negative example:** Jak v sekci Můj účet podám oznámení nezákonného obsahu? → `account_report_illegal_content`.

### 4.6 Outside the Alza domain (OOS) — `out_of_scope`

The user is asking a question unrelated to Alza, shopping or the retailer’s customer support. Number of leaf intents: 1.

#### Out-of-scope request — `oos`

- **When to assign:** A request genuinely outside the domain of Alza, shopping and its customer support; it must not merely be a customer request that is difficult to classify.
- **Positive example:** „Kdo napsal román Babička?“
- **Negative example:** Který notebook se hodí na programování? → `other_alzee_product_advice`.

## 5. Distinguishing similar intents

Some classes have similar names because they originate from different sections of customer support. The section from which an intent was derived is not always identifiable when classifying a user's text. The following rules are proposed conventions for more consistent annotation, not verified properties of all existing data.

| Similar intents | Decision rule |
| --- | --- |
| `order_pay_in_three` / `services_pay_in_three` | Selecting a payment method while placing a specific order / general terms of the service or management of an existing Pay in Three arrangement. If the text combines both requests without an identifiable main goal, set it aside for review. |
| `order_device_rental` / `services_device_rental` | Ordering a specific rental / general information or management of an existing rental. Merely mentioning a product is insufficient to distinguish them. |
| `order_business_purchase` / `account_business_purchase` | Company details for a specific order / setting up or saving company details in the customer account. |
| `account_report_illegal_content` / `other_report_illegal_content` | Explicitly requesting to submit a report through the account / general reporting or reporting through the Other section. If the submission route is not part of the request, use the general class by default. |
| `order_invoice_request` / `order_invoice_or_credit_note_payment` / `order_payment_refund` | Obtaining a document / paying an invoice or receiving payment for a specific credit note / refunding money already paid in general. |
| `claim_defective_goods` / `claim_status` / `claim_completed_follow_up` | Initiating a warranty claim / status of an ongoing claim / follow-up on a closed claim. |
| `claim_damaged_shipment` / `claim_defective_goods` | Damage to a shipment discovered in connection with delivery / a product defect handled through a standard warranty claim. Merely mentioning a malfunctioning product is insufficient to establish damage upon delivery. |
| `claim_incomplete_shipment` / `claim_wrong_goods` | A missing item or component / a different item or variant was delivered. |
| `return_goods` / `services_return_within_sixty_days` | A standard return request / explicit use of the 60-day return service. |
| `claim_defective_goods` / `services_extended_warranty` / `services_immediate_replacement` | Standard warranty claim / use of an extended warranty / use of immediate replacement. The additional service must be identifiable in the request. |
| `services_warranty_or_replacement_callback` / `services_extended_warranty` / `services_immediate_replacement` | A specific request for a telephone offer takes precedence over a general question about the service. Merely requesting a call about an ongoing issue is insufficient. |
| `services_shipment_insurance` / `services_damage_and_theft_insurance` / `services_insurance_withdrawal` | Transport insurance / device damage and theft insurance / withdrawal from an insurance agreement. |
| `services_trade_in` / `other_trade_in_bank_account` / `old_appliance_collection` | Trading in an old device or using it towards a new purchase / bank account for a trade-in payout / collection of an old electrical appliance. |
| `services_device_rental` / `other_alza_neo_payment_due_dates` | Rental management / a specific Alza NEO payment or its due date. |
| `order_change_or_extension` / `claim_alzabox_pickup_expired` | Extending or changing an order / missing the collection deadline for an item from a completed warranty claim. |
| `other_compliment_or_complaint` / `other_branch_and_alzabox_reviews` | General feedback / review of a particular branch or AlzaBox. If the main goal is resolving a specific order or warranty claim, use the corresponding specific intent. |
| `other_bug_report_or_suggestion` / other customer intents | General website bug or improvement suggestion / a specific request, e.g. resetting a password or verifying a price. |

## 6. Out-of-scope utterances (OOS)

The `oos` class identifies requests unrelated to the Alza customer support domain. In the current dataset, these utterances were taken from the Czech CS SQuAD dataset.

Examples:

| Utterance (Czech) | Decision | Reason |
| --- | --- | --- |
| Jaké bude zítra počasí? | `oos` | General information outside the domain. |
| Kolik je 15 krát 12? | `oos` | A standalone mathematical question outside the domain. |
| Kdo napsal Babičku? | `oos` | A general knowledge question. |
| Prodáváte knihu Babička v tištěném vydání? | `other_alzee_product_advice` | Product question in a shopping context. |
| Koupil jsem notebook, ale nefunguje mi klávesnice a chci ho reklamovat. | `claim_defective_goods` | An unambiguous customer request. |
| Dobrý den, potřebuji pomoct. | Review | Neither the specific request nor whether it is outside the domain is known. |

The decisive factor is not message length, the use of technical terminology or whether the message mentions Alza. Future extensions should also consider challenging OOS examples that resemble customer utterances linguistically but are genuinely outside the supported domain (e.g. asking for help returning a book to a public library).

An in-domain customer request for which the taxonomy lacks an appropriate class should be flagged for review as an uncovered intent. Do not automatically label it `oos`: the current OOS definition covers requests outside the domain, not all uncovered classes.

## 7. Ambiguous utterances and multiple requests

The current dataset is intended for single-label classification. An utterance containing multiple requests may be assigned to one intent only if the main request is clear from the text and the remaining information provides its context.

| Utterance (Czech) | Decision |
| --- | --- |
| Monitor už dva dny nedorazil, kdy ho dostanu? | `order_delay` |
| Monitor nedorazil a potřebuji fakturu pro účetní co nejdříve. | Review if it is unclear whether delivery or the invoice is the main request. |
| Reklamace je vyřízená, ale nestihl jsem si monitor vyzvednout z AlzaBoxu. Co mám dělat? | `claim_alzabox_pickup_expired` |
| Potřebuji změnit adresu. | Review – it is unclear whether this concerns a specific order or the address saved in the account. |
| Jak fungují platby na třetinku? | `services_pay_in_three`, because it is a general question about the service. |
| Chci koupit monitor na třetinku, ale potřebuji zjistit i podmínky služby. | Assign according to the main request; review if unclear. |

When reviewing an utterance, it is possible to record two candidate intents and a short note explaining why the case is disputed. Utterances with several equally important requests should not be added to an unambiguous single-label training dataset without further revision or clarification.

Review is a working status, not a new classification class. The value `review` therefore does not replace `intent_id` in the resulting JSONL files.

## 8. Annotation quality control

During future data reviews, check:

- that the assigned leaf intent exists in the taxonomy;
- that the main category corresponds to the leaf intent;
- that the utterance actually expresses the assigned intent;
- that the utterance does not contain several unrelated requests of equal importance;
- that OOS utterances are genuinely unrelated to the supported domain;
- that identical or semantically near-identical utterances do not have different labels;
- that the utterances do not contain real personal data.

If an independently assigned label disagrees with the original label, record the original label, the proposed replacement label and the reason for the change. After modifying the data, recreate the corresponding train/validation/test splits and check that identical or near-identical samples have not leaked between the splits.

Automatic checks of structure, length and duplicates are useful but do not replace human semantic review. Especially for overlapping intents, this manual is a proposed clarification of class boundaries. Review may require revising these rules or merging indistinguishable classes by agreement. Such a change would require updating both the taxonomy and the model evaluations.
